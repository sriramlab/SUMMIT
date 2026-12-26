"""A Bayesian regression of each trait on every variant at once, and what each chromosome predicts without a person's own trait.

Model, for trait y of n people with covariates Z and standardized genotypes X:

    y = Z a + X b + e,   e ~ N(0, s2),   b_j ~ sum_k pi_k N(0, v_k w_j),

with w_j = [2 p_j (1 - p_j)]^(1 + alpha) for a variant of frequency p_j, scaled to mean 1. The posterior is approximated by
independent variants (variational Bayes). Its means are updated a block of neighbouring variants at a time, with the residuals of
all traits kept up to date between blocks.

The heritability h2 of each trait is estimated first, by Haseman-Elston regression, from the read of the genotypes that also
gives the LD within blocks. It fixes s2 = 1 - h2 and the total variance of the effects, sum_k pi_k v_k = h2 / variants.

Every trait is fitted with two priors in the same passes: one normal distribution for all effects, and a mixture in which effects
of every size, from a quarter of the average variance to hundreds of times it, explain equal shares of the heritability
(`priors`). The first suits traits with very many small effects, the second those with some large ones. The two predictions are
then combined by least squares with weights of at least 0, on values that leave out each person's own trait. The weights pi are not
estimated from the data: the approximate posterior takes the effects of a very polygenic trait to be sparser than they are, and
then predicts it worse.

Out-of-sample values. The fitted value of a person contains their own trait value. The part of it, h_i = d fitted_i / d y_i,
gives the residual without that person, e_i / (1 - h_i), as in a linear smoother. h is nearly the same for everyone and is taken
as its mean, the trace of d fitted / d y over n. The covariates give K / n of it, K of them. A probe vector w of random signs
measures the rest: carried through the same updates, linearized, it gives w' (d (X b) / d y) w, whose expectation is the trace,
for every chromosome c apart (h_c). Small cohorts take the mean over several probes. The score of chromosome c for person i is

    x_ic' b_c - h_c e_i / (1 - h),     h = sum_c h_c + K / n,

and the sum over the chromosomes other than c is the prediction of y_i from them by the fit without person i. This is exact for
a linear smoother at convergence and close to it for the fits here, which stop when a pass changes little.

Relatives. When a table of related people is given, the scores of a person leave out the trait values of the whole family
(`family`), and the heritability is estimated without the listed pairs, which may share more than genes. Without this a test on
the residuals of a predictor is not valid among relatives: a relative's trait value holds the effect of the tested chromosome.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time
from typing import Iterator

import numpy as np
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

from .. import gwldcore
from ..core.genotype import GenotypeError, ParallelReader, open_genotypes
from ..core.products import open_products
from ..core.relatives import Relatives
from ..gwas.setup import Setup
from .family import Families
from .products import open_residuals

LIMITS = 0.001, 0.7, 0.95               # of the heritability of a fit; above the second, at most the estimate less 2 of its SE
LEAST = 0.05                            # of 1 - h; a fit that follows each person's own value more closely is not used


@dataclass(frozen=True)
class Options:
    block: int = 1000                   # variants updated together
    passes: int = 12                    # over the genotypes, at most
    tolerance: float = 0.001            # a trait is done when its prediction error falls by less than this share in a pass
    sweeps: int = 10                    # rounds of updates in a block, at most
    settled: float = 1e-4               # and none after a round whose updates are all below this (z squared)
    gram_people: int = 50_000           # people from whom the LD within a block is computed; it only steers the updates
    probe_people: int = 100_000         # at least this many random signs, over the probes, measure a trait's h; 16 probes at most
    alpha: float = -0.3                 # the variance of a variant's effect per allele is proportional to [2p(1 - p)]^alpha
    seed: int = 1
    device: str = "cpu"


@dataclass
class Fit:
    chromosomes: list
    people: np.ndarray                  # .fam rows, ascending
    own: np.ndarray                     # priors x chromosomes x traits: h_c
    explained: np.ndarray               # share of each trait's variance that the combined predictions explain
    heritability: np.ndarray            # that the fits use: the estimate within LIMITS
    combined: np.ndarray                # priors x traits: the weights of the predictions
    variants: int                       # with variation among the people
    history: list = field(default_factory=list)      # `explained` after each pass


def priors(variants: int) -> tuple[np.ndarray, np.ndarray]:
    """The variances v_k of the mixtures, as multiples of h2 / variants, and the weights pi of each prior (priors x components).
    The largest variance is about h2 / 500, or 1024 times the average when that is more."""
    size = 2.0 ** np.arange(-2, max(10, round(np.log2(variants / 500))) + 1)
    wide = 1.0 / (size.size * size)
    return np.r_[0.0, size], np.array([np.r_[0.0, np.where(size == 1.0, 1.0, 0.0)], np.r_[1.0 - wide.sum(), wide]])


def memory_needed(people: int, traits: int, variants: int, options: Options, related: int = 0) -> int:
    """About the bytes a fit uses: the person columns while they are made, the coefficients, the LD within blocks and the columns of
    the people with listed relatives."""
    fits = traits * len(priors(variants)[1])
    columns = (1 + _draws(people, options)) * fits
    return (8 * people * (2 * columns + 2 * fits) + 16 * variants * columns + 4 * variants * min(options.block, variants)
            + 8 * related * (4 * columns + 8 * fits))


def _draws(people: int, options: Options) -> int:
    """Probes per fit."""
    return int(np.clip(np.ceil(options.probe_people / people), 1, 16))


def chromosome_blocks(chromosome: np.ndarray, size: int) -> tuple[list, list]:
    """Blocks of at most `size` neighbouring variants as (index of the chromosome, first, stop), and the chromosomes."""
    edges = np.r_[0, np.flatnonzero(chromosome[1:] != chromosome[:-1]) + 1, chromosome.size]
    names, blocks = [], []
    for a, b in zip(edges, edges[1:]):
        name = str(chromosome[a])
        if name in names:
            raise GenotypeError(f"the variants of chromosome {name} are not next to each other in the genotype files; sort them")
        names.append(name)
        parts = max(1, int(np.ceil((b - a) / size)))
        cut = np.linspace(a, b, parts + 1).astype(int)
        blocks += [(len(names) - 1, int(lo), int(hi)) for lo, hi in zip(cut, cut[1:])]
    return blocks, names


def fit(setup: Setup, options: Options, create, log=None, variants: np.ndarray | None = None,
        relatives: Relatives | None = None) -> Fit:
    """Fit every trait of `setup` (summit.gwas.setup.prepare, linear model). `create`(chromosomes) gives an array to fill with
    scores, traits x chromosomes x people, in the order of Fit.people and on the scale of the traits. It is called once for each
    prior; the first array becomes the result and the others are not needed afterwards. `variants`: ascending rows of the variant
    table to use (default: all). `relatives`: pairs of related people of the genotype files."""
    chromosome = setup.bim["CHR"].to_numpy().astype(str)
    chosen = np.arange(chromosome.size) if variants is None else np.asarray(variants)
    blocks, names = chromosome_blocks(chromosome[chosen], options.block)
    order = np.argsort(setup.rows)
    products = open_products(options.device, setup.n_fam, setup.rows[order], ddof=0)
    n, T, K, draws = setup.n, setup.P, len(priors(chosen.size)[1]), _draws(setup.n, options)
    F = K * T                                                             # fits: every trait with the first prior, then the next
    C = (1 + draws) * F                                                   # and their probes
    people = setup.n_trait.astype(np.float64)
    size = np.sqrt(setup.yPy / people)
    if not (size > 0).all():
        raise GenotypeError(f"trait {setup.traits[int(np.argmin(size))]!r} has no variation left after the covariates")
    observed, design, y = setup.obs[order], setup.Z[order], setup.Ytilde[order] / size
    rng = np.random.default_rng(options.seed)
    probes = np.where(np.tile(observed, K * draws), rng.choice(np.array([-1.0, 1.0]), size=(n, C - F)), 0.0)
    # Coefficients of the covariates from Z'e: those of each trait's people, on the covariates the trait keeps.
    solve = np.concatenate([setup.Hinv * (setup.colmask[:, :, None] * setup.colmask[:, None, :])] * (C // T))
    start = probes - np.where(probes != 0, design @ _solve(solve[F:], design.T @ probes), 0.0)
    residuals = open_residuals(products, np.concatenate([y] * K + [start], axis=1), probes, design, options.gram_people)
    del start
    near = None if relatives is None else relatives.among(setup.rows[order])
    family = Families(near, observed, probes, design, K, len(names), residuals) if near is not None and near.pairs else None
    out = [create(names) for _ in range(K)]
    files = open_genotypes(setup.files, setup.n_fam, len(setup.bim))
    reader = ParallelReader(files)
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            held, grams, weights = [], [], []
            related = residuals.zeros(C - F)                              # X W X' times the probes
            square, along = np.zeros(T), 0.0                              # of X'y and of X' times the covariates' directions
            basis = np.linalg.qr(design)[0]
            began = time.perf_counter()
            for codes in _read_ahead(reader, chosen, blocks):
                block = residuals.block(codes)
                grams.append(residuals.gram(block))
                toward, w = residuals.scores(block, basis), _weights(block, options.alpha)
                square += w @ np.square(toward[:, :T])
                along += float((w @ np.square(toward[:, C:])).sum())
                residuals.add_product(block, w[:, None] * toward[:, F:C], related)
                weights.append(w)
                block.packed = None                                       # the counts stay, the genotypes do not
                held.append(block)
            weight = np.concatenate(weights)
            M, whole = int((weight > 0).sum()), float(weight.sum())
            if not M:
                raise GenotypeError("no variant varies among the people of the traits")
            weight *= M / whole
            related = np.where(probes != 0, products.to_host(related) / whole, 0.0)
            related -= np.where(probes != 0, design @ _solve(solve[F:], design.T @ related), 0.0)
            trace_square = np.square(related, dtype=np.float64).sum(axis=0).reshape(K * draws, T).mean(axis=0)
            square /= whole
            if family:                                                    # the regression without the listed pairs
                square, trace_square = square - near.products(y), trace_square - family.square[:, :T].sum(axis=0)
            h2 = _heritability(square, people - people / n * along / whole, trace_square, people,
                               people - setup.colmask.sum(axis=1))
            del related
            if log:
                log.info(f"LD within {len(blocks)} blocks of {M} variants and heritability (median {np.median(h2):.3f}): "
                         f"{time.perf_counter() - began:.0f} s")
            ratio, prior = priors(M)
            prior = np.repeat(prior, T, axis=0)
            each_people, noise, variance = np.tile(people, K), np.tile(1.0 - h2, K), np.tile(np.outer(h2 / M, ratio), (K, 1))
            fixed = np.tile(setup.colmask.sum(axis=1) / people, K)        # the covariates' part of h
            each, beta = np.zeros((len(names), C - F)), np.zeros((chosen.size, C))
            share = lambda: each.reshape(len(names), draws, F).mean(axis=1) / each_people              # h_c
            shift, active, before = np.zeros((design.shape[1], C)), np.ones(F, bool), np.full(F, np.inf)
            history = []
            for turn in range(1, options.passes + 1):
                began = time.perf_counter()
                coming = zip(blocks, _read_ahead(reader, chosen, blocks), held, grams)
                for index, ((c, lo, hi), codes, known, gram) in enumerate(coming):
                    block = residuals.block(codes, known)
                    part, change = np.ascontiguousarray(beta[lo:hi]), np.empty((hi - lo, C))
                    gwldcore.wg_posterior(gram, residuals.scores(block), each_people / n, np.where(active, noise, 0.0), prior,
                                          variance, weight[lo:hi], part, change, options.sweeps, options.settled)
                    beta[lo:hi] = part
                    cross, squares = residuals.advance(block, change, shift, each[c])
                    if family:
                        family.shifted(shift[:, F:])
                    shift = _solve(solve, cross)
                    if index + 1 == len(blocks) or blocks[index + 1][0] != c:
                        if family:
                            family.end(c)
                        for k, moved in enumerate(np.split(residuals.take_predicted(), K, axis=1)):
                            out[k][:, c] += moved.T
                rest = 1.0 - fixed - share().sum(axis=0)
                usable = rest > LEAST
                rest = np.maximum(rest, LEAST)
                left = residuals.host() - np.where(np.tile(observed, K), design @ shift[:, :F], 0.0)
                if family:                                                # the residuals without the person
                    left, eta = family.without(left, rest, family.shares(share()))
                else:
                    left /= rest
                combined, explained = _combine(y, np.where(usable, np.tile(y, K) - (1.0 - fixed) * left, 0.0))
                history.append(explained)
                if log:
                    log.info(f"pass {turn}: {time.perf_counter() - began:.0f} s; out of sample the variants explain "
                             f"{100 * np.median(explained):.2f}% of a trait's variance (median; highest "
                             f"{100 * explained.max():.2f}%)")
                error = np.square(left).sum(axis=0) / each_people if family else squares / each_people / np.square(rest)
                active &= before - error > options.tolerance * error
                before = error
                if not active.any():
                    break
            else:
                if log:
                    log.warn(f"the fit was still improving after {options.passes} passes; --passes allows more")
            if log and not usable.all():
                log.warn(f"{int((~usable).reshape(K, T).any(axis=0).sum())} trait(s) have too few people for the number of variants: "
                         "a fit that repeats each person's own value was left out of their predictions")
    finally:
        reader.close()
        files.close()
    own = share().reshape(len(names), K, T).transpose(1, 0, 2)
    shared = family.parts(left, eta) if family else None
    for t in range(T):
        seen = observed[:, t]
        for c in range(len(names)):
            values = np.zeros(n)
            for k in range(K):
                values += combined[k, t] * out[k][t, c]
                values[seen] -= combined[k, t] * own[k, c, t] * left[seen, k * T + t]
                if family:
                    values[family.people] -= combined[k, t] * shared(c, k * T + t)
            out[0][t, c] = values * size[t]
    return Fit(names, setup.rows[order], own, explained, h2, combined, M, history)


def _combine(y: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The weights of at least 0 (priors x traits) with which the predictions of a trait (people x fits) come closest to y, and
    the share of its variance that they explain together. A single prediction keeps the weight 1."""
    T = y.shape[1]
    K = predicted.shape[1] // T
    weights, explained = np.ones((K, T)), np.empty(T)
    for t in range(T):
        some = predicted[:, t::T]
        gram, toward, total = some.T @ some, some.T @ y[:, t], y[:, t] @ y[:, t]
        if K > 1:
            values, vectors = np.linalg.eigh(gram)
            root = np.sqrt(np.maximum(values, 1e-12 * max(values.max(), 1e-300)))
            weights[:, t] = nnls(root[:, None] * vectors.T, vectors.T @ toward / root)[0]
        g = weights[:, t]
        explained[t] = (2.0 * g @ toward - g @ gram @ g) / total
    return weights, explained


def _read_ahead(reader: ParallelReader, chosen: np.ndarray, blocks: list) -> Iterator[np.ndarray]:
    """The PLINK bytes of each block in turn, read while the block before it is in use."""
    def read(lo: int, hi: int) -> np.ndarray:
        rows, out = chosen[lo:hi], np.empty((hi - lo, reader.bytes_per_variant), np.uint8)
        edges = np.r_[0, np.flatnonzero(np.diff(rows) != 1) + 1, rows.size]                # runs of neighbours
        for a, b in zip(edges, edges[1:]):
            reader.read_into(out[a:b], int(rows[a]))
        return out

    with ThreadPoolExecutor(1, thread_name_prefix="summit-ahead") as thread:
        coming = None
        for (_, lo, hi), after in zip(blocks, [*blocks[1:], None]):
            codes = read(lo, hi) if coming is None else coming.result()
            coming = None if after is None else thread.submit(read, *after[1:])
            yield codes


def _solve(solve: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """Coefficients (covariates x columns) from Z'e (covariates x columns) and one inverse of Z'Z per column."""
    return np.einsum("ckl,lc->kc", solve, cross)


def _weights(block, alpha: float) -> np.ndarray:
    """[2p(1 - p)]^(1 + alpha) of a block's variants, 0 for those without variation."""
    p = np.clip(block.mean / 2.0, 0.0, 1.0)
    return np.where(block.varies, np.where(block.varies, 2.0 * p * (1.0 - p), 1.0) ** (1.0 + alpha), 0.0)


def _heritability(related, trace, trace_square, total, freedom) -> np.ndarray:
    """Haseman-Elston regression of each trait: y'Ky and y'y (`total`) on their expectations h2 tr(PKPK) + e tr(PK) and
    h2 tr(PK) + e tr(P), where P takes the covariates out. With few people for the number of variants the estimate has a large
    error, and a fit with a high value would nearly repeat each person's own value, from which no prediction without it can be
    told. High values are therefore used only as far as they are certain (`LIMITS`)."""
    spread = np.maximum(trace_square - np.square(trace) / freedom, 1e-300)
    found = np.nan_to_num((related - trace * total / freedom) / spread, nan=LIMITS[0])
    error = np.sqrt(2.0 / spread)                                         # without heritability, for a trait of variance 1
    return np.clip(found, LIMITS[0], np.clip(np.minimum(found, 1.0) - 2.0 * error, *LIMITS[1:]))
