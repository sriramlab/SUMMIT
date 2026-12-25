"""A Bayesian regression of each trait on every variant at once, and what each chromosome predicts without a person's own trait.

Model, for trait y of n people with covariates Z and standardized genotypes X:

    y = Z a + X b + e,   e ~ N(0, s2),   b_j ~ sum_k pi_k N(0, v_k w_j),

with fixed variances v_k from far below to far above the average, h2 / variants, and w_j = [2 p_j (1 - p_j)]^(1 + alpha) with
mean 1 for a variant of frequency p_j. The posterior is approximated by independent variants (variational Bayes). Its means are updated a block of
neighbouring variants at a time, with the residuals of all traits kept up to date between blocks.

The heritability h2 of each trait is estimated first, by Haseman-Elston regression, from the read of the genotypes that also
gives the LD within blocks. It fixes s2 = 1 - h2 and the total variance of the effects, sum_k pi_k v_k = h2 / variants; pi,
at first almost all on the average variance, is estimated along the way under that constraint (it maximizes the bound on the
likelihood). The approximate posterior is too
narrow to estimate all three itself: it gives polygenic traits too little variance and predicts them worse.

Out-of-sample values. The fitted value of a person contains their own trait value. The part of it, h_i = d fitted_i / d y_i,
gives the value without that person, y_i - e_i / (1 - h_i), as in the leave-one-out residual of a linear smoother. h is
nearly the same for everyone and is taken as its mean, the trace of d fitted / d y over n. A probe vector w of random signs
measures it: carried through the same updates, linearized, it gives w' (d fitted / d y) w, whose expectation is the trace, for
the genome and for every chromosome c apart (h_c). Small cohorts take the mean over several probes. The score of chromosome c for person i is then

    x_ic' b_c - h_c e_i / (1 - h),

and the sum over the chromosomes other than c is the prediction of y_i from them by the fit without person i.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time
from typing import Iterator

import numpy as np
from threadpoolctl import threadpool_limits

from .. import gwldcore
from ..core.genotype import GenotypeError, ParallelReader, open_genotypes
from ..core.products import open_products
from ..gwas.setup import Setup
from .products import open_residuals

VARIANCES = (0.0, *(2.0 ** k for k in range(-6, 11)))      # of the mixture, times h2 / variants
LIMITS = 0.001, 0.95                    # of the heritability estimate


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
    own: np.ndarray                     # chromosomes x traits: h_c
    explained: np.ndarray               # share of each trait's variance predicted without the person's own value
    heritability: np.ndarray            # of the first step, within LIMITS
    weights: np.ndarray                 # traits x components: pi
    variants: int                       # with variation among the people
    history: list = field(default_factory=list)      # `explained` after each pass


def memory_needed(people: int, traits: int, variants: int, options: Options) -> int:
    """About the bytes a fit uses: the person columns while they are made, the coefficients and the LD within blocks."""
    columns = (1 + _draws(people, options)) * traits
    return 8 * people * (2 * columns + 2 * traits) + 16 * variants * columns + 4 * variants * min(options.block, variants)


def _draws(people: int, options: Options) -> int:
    """Probes per trait."""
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


def fit(setup: Setup, options: Options, create, log=None, variants: np.ndarray | None = None) -> Fit:
    """Fit every trait of `setup` (summit.gwas.setup.prepare, linear model). `create`(chromosomes) gives the array to fill with
    the scores, traits x chromosomes x people, in the order of Fit.people and on the scale of the traits. `variants`: ascending
    rows of the variant table to use (default: all)."""
    order = np.argsort(setup.rows)
    products = open_products(options.device, setup.n_fam, setup.rows[order], ddof=0)
    n, T = setup.n, setup.P
    draws = _draws(n, options)
    C = (1 + draws) * T
    people = setup.n_trait.astype(np.float64)
    size = np.sqrt(setup.yPy / people)
    if not (size > 0).all():
        raise GenotypeError(f"trait {setup.traits[int(np.argmin(size))]!r} has no variation left after the covariates")
    observed, design = setup.obs[order], setup.Z[order]
    rng = np.random.default_rng(options.seed)
    probes = np.where(np.tile(observed, draws), rng.choice(np.array([-1.0, 1.0]), size=(n, draws * T)), 0.0)
    # Coefficients of the covariates from Z'e: those of each trait's people, on the covariates the trait keeps.
    solve = setup.Hinv * (setup.colmask[:, :, None] * setup.colmask[:, None, :])
    solve = np.concatenate([solve] * (1 + draws))
    start = probes - np.where(probes != 0, design @ _solve(solve[T:], design.T @ probes), 0.0)
    start = np.concatenate([setup.Ytilde[order] / size, start], axis=1)
    residuals = open_residuals(products, start, probes, design, options.gram_people)
    del start
    chromosome = setup.bim["CHR"].to_numpy().astype(str)
    chosen = np.arange(chromosome.size) if variants is None else np.asarray(variants)
    blocks, names = chromosome_blocks(chromosome[chosen], options.block)
    out = create(names)
    files = open_genotypes(setup.files, setup.n_fam, len(setup.bim))
    reader = ParallelReader(files)
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            held, grams, weights = [], [], []
            square, along = np.zeros(T), 0.0                              # of X'y and of X' times the covariates' directions
            basis = np.linalg.qr(design)[0]
            began = time.perf_counter()
            for codes in _read_ahead(reader, chosen, blocks):
                block = residuals.block(codes)
                grams.append(residuals.gram(block))
                toward, w = residuals.scores(block, basis), _weights(block, options.alpha)
                square += w @ np.square(toward[:, :T])
                along += float((w @ np.square(toward[:, C:])).sum())
                residuals.predict(block, w[:, None] * toward[:, T: 2 * T])
                weights.append(w)
                block.packed = None                                       # the counts stay, the genotypes do not
                held.append(block)
            weight = np.concatenate(weights)
            M, whole = int((weight > 0).sum()), float(weight.sum())
            if not M:
                raise GenotypeError("no variant varies among the people of the traits")
            weight *= M / whole
            related = residuals.take_predicted() / whole
            related = np.where(observed, related - design @ _solve(solve[:T], design.T @ np.where(observed, related, 0.0)), 0.0)
            h2 = _heritability(square / whole, people - people / n * along / whole, np.square(related, dtype=np.float64).sum(axis=0),
                               people, people - setup.colmask.sum(axis=1))
            del related
            if log:
                log.info(f"LD within {len(blocks)} blocks of {M} variants and heritability (median {np.median(h2):.3f}): "
                         f"{time.perf_counter() - began:.0f} s")
            ratio = np.array(VARIANCES)
            variance, prior = np.outer(h2 / M, ratio), _anchored(np.tile(np.where(ratio == 1.0, 1.0, 0.01), (T, 1)), ratio)
            count = np.stack([prior * block.varies.sum() for block in held])
            each, beta = np.zeros((len(names), draws * T)), np.zeros((chosen.size, C))
            share = lambda: each.reshape(len(names), draws, T).mean(axis=1) / people          # h_c
            shift, squares, active = np.zeros((design.shape[1], C)), people.copy(), np.ones(T, bool)
            result, before = Fit(names, setup.rows[order], share(), np.zeros(T), h2, prior, M), np.full(T, np.inf)
            for turn in range(1, options.passes + 1):
                began = time.perf_counter()
                for index, ((c, lo, hi), codes, known, gram) in enumerate(zip(blocks, _read_ahead(reader, chosen, blocks), held, grams)):
                    block = residuals.block(codes, known)
                    prior = _anchored(count.sum(axis=0), ratio)
                    part, change = np.ascontiguousarray(beta[lo:hi]), np.empty((hi - lo, C))
                    gwldcore.wg_posterior(gram, residuals.scores(block), people / n, np.where(active, 1.0 - h2, 0.0), prior, variance,
                                          weight[lo:hi], part, change, count[index], options.sweeps, options.settled)
                    beta[lo:hi] = part
                    cross, squares = residuals.advance(block, change, shift, each[c])
                    shift = _solve(solve, cross)
                    if index + 1 == len(blocks) or blocks[index + 1][0] != c:
                        out[:, c] += residuals.take_predicted().T
                error = squares / people / np.square(1.0 - share().sum(axis=0))
                result.explained, result.weights = 1.0 - error, prior
                result.history.append(result.explained)
                if log:
                    log.info(f"pass {turn}: {time.perf_counter() - began:.0f} s; out of sample the variants explain "
                             f"{100 * np.median(result.explained):.2f}% of a trait's variance (median; highest "
                             f"{100 * result.explained.max():.2f}%)")
                active &= before - error > options.tolerance * error
                before = error
                if not active.any():
                    break
            else:
                if log:
                    log.warn(f"the fit was still improving after {options.passes} passes; --passes allows more")
    finally:
        reader.close()
        files.close()
    result.own = own = share()
    left = residuals.host() / (1.0 - own.sum(axis=0))
    for t in range(T):
        seen = observed[:, t]
        for c in range(len(names)):
            values = np.array(out[t, c])
            values[seen] -= (own[c, t] * left[seen, t]).astype(np.float32)
            out[t, c] = values * np.float32(size[t])
    return result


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
    h2 tr(PK) + e tr(P), where P takes the covariates out."""
    found = (related - trace * total / freedom) / (trace_square - np.square(trace) / freedom)
    return np.clip(np.nan_to_num(found, nan=LIMITS[0]), *LIMITS)


def _anchored(count: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """The weights pi that maximize sum_k count_k log pi_k with sum_k pi_k = 1 and sum_k pi_k ratio_k = 1, trait by trait. They
    are proportional to count_k / (1 + b (ratio_k - 1)), with the multiplier b found by bisection."""
    if ratio.size == 1:
        return np.ones_like(count)
    apart = ratio - 1.0
    low, high = np.full(len(count), -1.0 / apart.max()), np.full(len(count), -1.0 / apart.min())
    for _ in range(60):
        b = 0.5 * (low + high)
        above = (count * apart / (1.0 + b[:, None] * apart)).sum(axis=1) > 0
        low, high = np.where(above, b, low), np.where(above, high, b)
    pi = count / (1.0 + (0.5 * (low + high))[:, None] * apart)
    return np.ascontiguousarray(pi / pi.sum(axis=1, keepdims=True))
