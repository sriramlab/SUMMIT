"""summit fit factor: factor models of the genetic covariance matrix of several traits.

Everything that the output gives an error for is computed again without each jackknife block, with the weights recomputed as well, so that
one rule serves the loadings, the correlations of the factors and the residuals. The test of fit refers the weighted residual sum of
squares to a scaled chi-square distribution whose mean and variance come from the blocks.
"""
from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ..core import cli as core_cli
from ..core import io as core_io
from ..core.jackknife import block_contributions, delete_one_se
from ..core.log import RunLog
from ..core.model import Model, given_model, identifier, matrix_group, model_path, read_model, unique_identifiers, write_model, Group
from . import model as factor_model
from .model import Design, FactorError

NO_HERITABILITY, WEAK_HERITABILITY = 2.0, 4.0        # estimate over standard error
OUTPUTS = {"loadings": ".factor.tsv", "fit": ".factor_fit.tsv", "correlations": ".factor_rg.tsv", "residuals": ".factor_residuals.tsv"}


@dataclass
class Matrix:
    """The genetic covariance matrix of the traits, with its delete-one replicates."""
    source: Model
    traits: list
    G: np.ndarray
    replicates: np.ndarray                           # blocks x traits x traits
    sizes: np.ndarray                                # weight of each block
    noise: np.ndarray | None                         # overlapping covariance of the GWAS, traits x traits
    noise_se: np.ndarray | None = None               # its standard error, 0 where it is known

    def __post_init__(self) -> None:
        self.own, self.contributions = block_contributions(self.G, self.replicates, self.sizes)
        self.variance = np.square(self.contributions).sum(axis=0)

    def without(self, b: int) -> np.ndarray:
        """The jackknife variances of the entries from the blocks other than b."""
        w = np.delete(self.sizes, b) / (1.0 - self.sizes[b])
        own = np.delete(self.own, b, axis=0)
        return np.einsum("b,bij->ij", w * w / (1.0 - w), np.square(own - np.einsum("b,bij->ij", w, own)))

    @property
    def usual_block(self) -> float:
        """The share of one block that chance alone hardly ever exceeds: the largest of B squared normal errors is about 2 log B, and
        twice that is allowed (0.11 for 200 blocks)."""
        return 4.0 * np.log(len(self.sizes)) / len(self.sizes)

    def largest_block(self) -> np.ndarray:
        """The largest share of one block in the jackknife variance of each trait's heritability."""
        diagonal = np.square(np.einsum("bii->bi", self.contributions))
        return diagonal.max(axis=0) / diagonal.sum(axis=0)


def read_matrix(path: str, wanted=None, least: int = 3) -> Matrix:
    source = read_model(given_model(path))
    name, group = source.genetic_covariance()
    if len(group.axes) != 2 or group.axes[0] != group.axes[1]:
        raise FactorError(f"{path}: {name} is not a matrix over one set of traits")
    traits = list(group.axes[0])
    absent = [t for t in wanted or () if t not in traits]
    if absent:
        raise FactorError(f"{path} has no trait {', '.join(absent)}; it has {', '.join(traits)}")
    keep = [traits.index(t) for t in wanted] if wanted else range(len(traits))
    at = np.ix_(keep, keep)
    G, replicates = group.values(source.estimate)[at], group.values(source.replicates)[(slice(None), *at)]
    traits = [traits[k] for k in keep]
    if len(traits) < least:
        raise FactorError(f"a factor model needs at least three traits, and there {'is one' if len(traits) == 1 else 'are two'}: {', '.join(traits)}")
    missing = [f"{traits[i]} and {traits[j]}" for i, j in zip(*np.triu_indices(len(traits)))
               if not (np.isfinite(G[i, j]) and np.isfinite(replicates[:, i, j]).all())]
    if missing:
        raise FactorError(f"{path} has no estimate for {len(missing)} pair(s) of traits, such as {missing[0]}")
    if source.n_blocks < 20:
        raise FactorError(f"{path} has {source.n_blocks} jackknife blocks; fit the matrix again with more (--njack)")
    if not np.all(np.asarray(source.block_weights) > 0):
        raise FactorError(f"{path} has jackknife blocks without SNPs; fit the matrix again with fewer blocks (--njack)")
    noise, noise_se = (None if name not in source.extra else source.extra[name][at] for name in ("overlap_covariance", "overlap_covariance_se"))
    return Matrix(source, traits, G, replicates, np.asarray(source.block_weights), noise, noise_se)


def check_heritability(m: Matrix, log, tested: bool = True) -> None:
    h2 = np.diag(m.G)
    ratio = h2 / np.sqrt(np.diag(m.variance))
    bad = [f"{t} ({h:.3g}, {r:.1f} standard errors)" for t, h, r in zip(m.traits, h2, ratio) if not r > NO_HERITABILITY]
    if bad:
        raise FactorError(f"the heritability of {', '.join(bad)} is not clearly above 0, and a loading on a factor is then not defined; "
                          "leave the trait out (--trait)")
    weak = [t for t, r in zip(m.traits, ratio) if r < WEAK_HERITABILITY]
    if weak:
        log.warn(f"the heritability of {', '.join(weak)} is less than {WEAK_HERITABILITY:.0f} standard errors from 0; the loadings are imprecise")
    one = [f"{t} ({share:.0%})" for t, share in zip(m.traits, m.largest_block()) if share > m.usual_block]
    if one:
        log.warn(f"one jackknife block gives much of the variance of the heritability of {', '.join(one)}, as when a trait has a very "
                 f"strong locus. {'The P value of the test of fit and the' if tested else 'The'} standard errors are then approximate")


class Undetermined(FactorError):
    """The matrix does not determine the parameters of the model."""


# ------------------------------------------------------------------------------------------------------- one model
@dataclass
class Solution:
    """A fitted model with its replicates. Loadings are standardized: correlations with the factor when factors are uncorrelated."""
    matrix: Matrix
    fitted: factor_model.Fitted
    refits: np.ndarray                               # blocks x parameters
    factors: list
    unsettled: int = 0                               # refits whose solver did not reach a minimum

    def __post_init__(self) -> None:
        self.design = self.fitted.design
        self.rotation = None
        if self.design.exploratory:
            self.rotation = self._turned(self.fitted.t, None)[0]
        self.at_full = self._quantities(self.fitted.t, self.matrix.G)
        every = [self._quantities(t, G) for t, G in zip(self.refits, self.matrix.replicates)]
        self.at_blocks = {name: np.stack([q[name] for q in every]) for name in self.at_full}

    def _turned(self, t: np.ndarray, target) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(L, F, S) with the factors rotated when they were explored: the full fit by the criterion, those without a block to be as
        close to it as possible."""
        L, F, S = self.design.split(t)
        if not self.design.exploratory:
            return L, F, S
        if target is None:
            return (*factor_model.oblimin(L), S)
        turn = np.linalg.lstsq(L, target, rcond=None)[0]
        turn = turn * np.sqrt(np.square(np.linalg.inv(turn)).sum(axis=1))       # the factors have the variance 1
        back = np.linalg.inv(turn)
        return L @ turn, back @ back.T, S

    def _quantities(self, t: np.ndarray, G: np.ndarray) -> dict:
        L, F, S = self._turned(t, self.rotation)
        size = np.sqrt(np.diag(G))
        unit = np.outer(size, size)
        return {"loadings": L / size[:, None], "correlations": F, "specific": S / unit, "h2": np.diag(G).copy(),
                "residuals": (G - self.design.implied(t)) / unit}

    def se(self, name: str) -> np.ndarray:
        return delete_one_se(self.at_full[name], self.at_blocks[name], self.matrix.sizes)

    def test(self) -> dict:
        """The test of fit. The residual sum of squares is a weighted sum of chi-squares, and a scaled chi-square with the same mean and
        variance stands for it. The sum of the squared weights is freed of what the sampling of the blocks adds, which counts when the
        matrix has more entries than there are blocks."""
        df, m = self.design.df, self.matrix
        if df == 0:
            return dict(df=0, effective_df=None, chi2=None, p=None)
        i, j = np.triu_indices(len(m.traits))
        x = m.contributions[:, i, j] / np.sqrt(m.variance[i, j])
        q = np.linalg.qr(self.fitted.scaled)[0]
        left = x - (x @ q) @ q.T
        products, n = left @ left.T, 1.0 / np.square(m.sizes).sum() - 1.0
        mean = float(np.trace(products))
        squares = n * n / ((n - 1.0) * (n + 2.0)) * (float(np.square(products).sum()) - mean * mean / n)
        effective = min(mean * mean / squares, df) if squares > 0 else df
        value = self.fitted.loss * effective / mean
        return dict(df=df, effective_df=float(effective), chi2=float(value), p=float(chi2.sf(value, effective)))

    def improper(self) -> list:
        """The traits whose specific variance is estimated below 0."""
        return [t for t, v in zip(self.matrix.traits, np.diag(self.at_full["specific"])) if v < 0]

    def misfit(self) -> dict:
        """The residual genetic correlations: the largest with its pair and error, and their root mean square less what errors add."""
        i, j = np.triu_indices(len(self.matrix.traits), 1)
        r, se = self.at_full["residuals"][i, j], self.se("residuals")[i, j]
        k = int(np.argmax(np.abs(r)))
        return dict(pair=(self.matrix.traits[i[k]], self.matrix.traits[j[k]]), largest=float(r[k]), largest_se=float(se[k]),
                    rms=float(np.sqrt(max(np.mean(r * r - se * se), 0.0))))

    def prediction(self) -> np.ndarray:
        """For each block, the weighted squared distance of its own matrix from the model fitted without it."""
        m, (i, j) = self.matrix, np.triu_indices(len(self.matrix.traits))
        implied = np.stack([self.design.implied(t) for t in self.refits])
        return (np.square(m.own - implied)[:, i, j] / m.variance[i, j]).sum(axis=1)


def solve(m: Matrix, design: Design, factors: list) -> Solution:
    found = factor_model.fit(m.G, m.variance, design)
    if not (found.settled and factor_model.identified(found)):
        raise Undetermined(_unidentified(m, design, factors))
    refits = [factor_model.fit(G, m.without(b), design, found.t) for b, G in enumerate(m.replicates)]
    return Solution(m, found, np.stack([r.t for r in refits]), factors, sum(not r.settled for r in refits))


def _unidentified(m: Matrix, design: Design, factors: list) -> str:
    few = [f"{name} ({count})" for name, count in zip(factors, design.pattern.sum(axis=0)) if count < 3]
    text = "the genetic covariances do not determine this model"
    if design.exploratory:
        return f"{text}; use fewer factors than {design.factors}, or leave out traits whose genetic covariances with the others are near 0"
    return text + (f"; factors with fewer than three traits, {', '.join(few)}, need clear correlations with the others" if few
                   else "; use fewer factors, let fewer traits load on more than one, or leave out traits whose genetic covariances with the others are near 0")


# ------------------------------------------------------------------------------------------------------- what is asked for
def named_design(m: Matrix, given: list, together: tuple, correlated: bool) -> tuple[Design, list]:
    pattern, names = np.zeros((len(m.traits), len(given)), dtype=bool), []
    for f, text in enumerate(given):
        name, sep, listed = text.partition("=")
        members = core_cli.split_list([listed])
        if not sep or not name.strip() or not members:
            raise FactorError(f"--factor {text!r}: write NAME=TRAIT,TRAIT,...")
        absent = [t for t in members if t not in m.traits]
        if absent:
            raise FactorError(f"--factor {name}: no trait {', '.join(absent)}; the traits are {', '.join(m.traits)}")
        pattern[[m.traits.index(t) for t in members], f] = True
        names.append(name.strip())
    if len(set(names)) != len(names) or set(names) & set(m.traits):
        raise FactorError("give each factor a name of its own, different from those of the traits")
    alone = [name for name, count in zip(names, pattern.sum(axis=0)) if count < 2]
    if alone:
        raise FactorError(f"a factor needs at least two traits: {', '.join(alone)}")
    return Design(pattern, correlated and len(names) > 1, together), names


def pairs_of(m: Matrix, given) -> tuple:
    found = []
    for text in given or ():
        pair = core_cli.split_list([text])
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(m.traits):
            raise FactorError(f"--same {text!r}: name two of the traits, as in --same systolic,diastolic")
        found.append(tuple(sorted(m.traits.index(t) for t in pair)))
    if len(set(found)) != len(found):
        raise FactorError("--same names a pair twice")
    return tuple(found)


def number_range(text: str) -> tuple[int, int]:
    low, sep, high = str(text).partition("-")
    try:
        low, high = int(low), int(high) if sep else int(low)
    except ValueError:
        raise core_cli.CommandError(f"--factors {text!r}: give a number of factors, or a range such as 1-4") from None
    if not 1 <= low <= high:
        raise core_cli.CommandError(f"--factors {text!r}: give a number of factors, or a range such as 1-4")
    return low, high


# ------------------------------------------------------------------------------------------------------- output
def loading_table(s: Solution) -> pd.DataFrame:
    m = s.matrix
    table = pd.DataFrame({"TRAIT": m.traits, "H2": s.at_full["h2"], "H2_SE": s.se("h2")})
    se = s.se("loadings")
    for f, name in enumerate(s.factors):
        on = s.design.pattern[:, f] | s.design.exploratory
        table[name] = np.where(on, s.at_full["loadings"][:, f], np.nan)
        if not s.design.exploratory:                 # the error of a rotated loading would lack that of the rotation
            table[f"{name}_SE"] = np.where(on, se[:, f], np.nan)
    return table.assign(SPECIFIC=np.diag(s.at_full["specific"]), SPECIFIC_SE=np.diag(s.se("specific")), LARGEST_BLOCK=m.largest_block())


def pair_table(names: list, first: str, columns: dict) -> pd.DataFrame:
    i, j = np.triu_indices(len(names), 1)
    names = np.array(names, dtype=object)
    return pd.DataFrame({f"{first}1": names[i], f"{first}2": names[j], **{name: values[i, j] for name, values in columns.items()}})


def fit_row(s: Solution, before: Solution | None) -> dict:
    test, off = s.test(), s.misfit()
    row = dict(FACTORS=s.design.factors, PARAMETERS=s.design.parameters, DF=test["df"], CHI2=test["chi2"], EFFECTIVE_DF=test["effective_df"], P=test["p"],
               RESIDUAL_RMS=off["rms"], RESIDUAL_LARGEST=off["largest"], RESIDUAL_SE=off["largest_se"], RESIDUAL_PAIR=",".join(off["pair"]),
               LARGEST_BLOCK=float(s.matrix.largest_block().max()), IMPROPER=",".join(s.improper()) or None, GAIN=None, GAIN_SE=None)
    if before is not None:
        w, gain = s.matrix.sizes, before.prediction() - s.prediction()
        mean = float(w @ gain)
        row.update(GAIN=mean, GAIN_SE=float(np.sqrt((w * w / (1.0 - w)) @ np.square(gain - mean))))
    return row


def as_model(s: Solution, status: str | None) -> Model:
    """The fit as a model file, on the blocks of the matrix it was fitted to. ``summit report`` computes functions of its parameters and
    ``summit sumstats factor`` reads it."""
    m, names, full, blocks, groups = s.matrix, [], [], [], {}
    K, F = s.design.pattern.shape

    def add(group: str, key: str, at: tuple, shape: tuple, labels: list, axes: tuple, axis_names: tuple) -> None:
        index = np.full(shape, -1, dtype=np.int64)
        for place, label in zip(zip(*at), labels):
            index[place] = len(names)
            if group in ("correlation", "specific") and len(place) == 2:
                index[place[::-1]] = len(names)
            names.append(identifier(group, *label))
            full.append(s.at_full[key][place])
            blocks.append(s.at_blocks[key][(slice(None), *place)])
        groups[group] = Group(axes=axes, index=index, axis_names=axis_names)

    on = np.nonzero(s.design.pattern | s.design.exploratory)
    add("loading", "loadings", on, (K, F), [(m.traits[a], s.factors[f]) for a, f in zip(*on)], (tuple(m.traits), tuple(s.factors)), ("trait", "factor"))
    if F > 1:
        pairs = np.triu_indices(F, 1)
        add("correlation", "correlations", pairs, (F, F), [(s.factors[a], s.factors[b]) for a, b in zip(*pairs)], (tuple(s.factors),) * 2, ("factor", "factor"))
    own = [(a, a) for a in range(K)] + list(s.design.together)
    add("specific", "specific", tuple(np.array(own).T), (K, K), [(m.traits[a],) if a == b else (m.traits[a], m.traits[b]) for a, b in own],
        (tuple(m.traits),) * 2, ("trait", "trait"))
    add("h2", "h2", (np.arange(K),), (K,), [(t,) for t in m.traits], (tuple(m.traits),), ("trait",))
    test, off = s.test(), s.misfit()
    notes = ["loadings are standardized, and specific holds the shares of the heritability that no factor explains"]
    if s.design.exploratory and F > 1:
        notes.append("the standard errors of the loadings and correlations are those for a given rotation of the factors")
    return Model(parameters=unique_identifiers(names), estimate=np.array(full), replicates=np.column_stack(blocks), block_weights=m.sizes,
                 blocks=m.source.blocks, groups=groups, command="fit", keywords=["factor"], status=status, traits=list(m.traits),
                 sample={"factors": F, "exploratory": bool(s.design.exploratory), "df": test["df"],
                         **{k: None if v is None else float(f"{v:.6g}") for k, v in (("chi2", test["chi2"]), ("p", test["p"]), ("residual_rms", off["rms"]))}},
                 counts=dict(m.source.counts), source={"made_from": m.source.path or ""}, notes=notes,
                 extra={"together": np.array(s.design.together, dtype=np.int64).reshape(-1, 2),
                        **({} if m.noise is None else {"overlap_covariance": m.noise}),
                        **({} if m.noise_se is None else {"overlap_covariance_se": m.noise_se})}).validate()


def report(s: Solution, row: dict, log) -> None:
    from ..core.functions import format_value as show
    m, F, full = s.matrix, s.design.factors, s.at_full
    fit_text = "the model has no degree of freedom left, so its fit cannot be tested" if not row["DF"] else \
        f"test of fit: chi-square {row['CHI2']:.1f} with {row['EFFECTIVE_DF']:.1f} effective degrees of freedom ({row['DF']} free entries), P = {show(row['P'])}" + (
            " (approximate)" if row["LARGEST_BLOCK"] > m.usual_block else "")
    log.info(f"{F} factor(s), {row['PARAMETERS']} parameters; {fit_text}")
    log.info(f"residual genetic correlations: root mean square {row['RESIDUAL_RMS']:.3f}, largest {row['RESIDUAL_LARGEST']:.3f} "
             f"(SE {row['RESIDUAL_SE']:.3f}) between {row['RESIDUAL_PAIR'].replace(',', ' and ')}")
    if s.unsettled:
        log.warn(f"{s.unsettled} of the {len(s.refits)} fits without one block did not converge, and the standard errors are unreliable; the model may "
                 "have too many factors")
    se = s.se("correlations")
    for a, b in zip(*np.triu_indices(F, 1)):
        log.info(f"genetic correlation of {s.factors[a]} and {s.factors[b]}: {full['correlations'][a, b]:.3f}"
                 + ("" if s.design.exploratory else f" (SE {se[a, b]:.3f})"))
    over = s.improper()
    if over:
        log.warn(f"the factors explain more than the heritability of {', '.join(over)} (the specific variance is below 0); another number of "
                 "factors, or --same for traits that measure the same thing, may fit better")
    if (np.abs(full["correlations"][np.triu_indices(F, 1)]) > 1).any():
        log.warn("two factors have an estimated correlation beyond 1; they are not distinct in these data")
    few = [f"{name} ({n})" for name, n in zip(s.factors, s.design.pattern.sum(axis=0)) if n < 4 and not s.design.exploratory]
    if few:
        log.info(f"factors with three traits or fewer, {', '.join(few)}, add nothing to the test of fit by themselves")


def run_fit(args) -> None:
    low, high = number_range(args.factors) if args.factors else (0, 0)
    args.model = str(given_model(args.model))
    paths = {name: args.out + suffix for name, suffix in OUTPUTS.items()}
    paths["model"] = str(model_path(args.out))
    if high > low:
        paths = {"fit": paths["fit"]}
    if any(os.path.exists(path) and os.path.samefile(path, args.model) for path in paths.values() if os.path.exists(args.model)):
        raise core_cli.CommandError(f"--out {args.out} would replace {args.model}, the matrix itself; choose another --out")
    if not args.overwrite:
        for path in paths.values():
            if os.path.exists(path):
                raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
    if args.dry_run:
        core_cli.print_plan([f"summit fit factor: the matrix of {args.model}", f"  writes {', '.join(paths.values())}"])
        return
    from ..commands.registry import route_status
    with RunLog(args.out + ".factor", command="factor", argv=args.argv, quiet=args.quiet) as log:
        m = read_matrix(args.model, core_cli.split_list(args.trait))
        if args.factor:                              # a trait of no factor says nothing about them
            used = named_design(m, args.factor, (), False)[0].pattern.any(axis=1)
            if not used.all():
                log.info(f"on no factor and not used: {', '.join(t for t, on in zip(m.traits, used) if not on)}")
                m = read_matrix(args.model, [t for t, on in zip(m.traits, used) if on])
        log.info(f"{len(m.traits)} traits, {len(m.sizes)} jackknife blocks from {args.model}")
        check_heritability(m, log)
        together = pairs_of(m, args.same)
        write = lambda name, table: (core_io.atomic_write_text(paths[name], table.to_csv(sep="\t", index=False, na_rep="NA", float_format="%.6g")),
                                     log.info(f"wrote {paths[name]}"))
        if args.factor:
            design, names = named_design(m, args.factor, together, not args.uncorrelated)
            if design.df < 0:
                raise FactorError(f"the model has {design.parameters} parameters and the matrix {design.df + design.parameters} entries; use fewer")
            solution, rows = solve(m, design, names), []
            rows.append(fit_row(solution, None))
        else:
            size, rows, solution = np.sqrt(np.diag(m.G)), [], None
            R = m.G / np.outer(size, size)
            for count in range(low, high + 1):
                design = Design.exploring(R, count, together)
                if design.df < 0:
                    text = f"{count} factors have more parameters than the matrix of {len(m.traits)} traits has entries"
                    if not rows:
                        raise FactorError(text)
                    log.info(f"{text}, so the comparison stops here")
                    break
                before = solution
                try:
                    solution = solve(m, design, [f"F{f + 1}" for f in range(count)])
                except Undetermined:
                    if low == high:
                        raise
                    log.info(f"{count} factors are more than the matrix determines, so the comparison stops here")
                    break
                rows.append(fit_row(solution, before))
                if high > low and solution.unsettled:
                    log.warn(f"{count} factors: {solution.unsettled} of the fits without one block did not converge")
            if not rows:
                raise Undetermined(f"the matrix of these {len(m.traits)} traits does not determine {low} factors; use fewer")
        write("fit", pd.DataFrame(rows).astype({"DF": int}))
        if high > low:
            log.info("one more factor is supported when GAIN, the fall of the prediction error of blocks that were left out, exceeds twice its "
                     "standard error GAIN_SE; run again with the number of factors chosen")
            return
        report(solution, rows[0], log)
        write("loadings", loading_table(solution))
        if solution.design.factors > 1:
            rg = {"RG": solution.at_full["correlations"]}
            write("correlations", pair_table(solution.factors, "FACTOR", rg if solution.design.exploratory else {**rg, "SE": solution.se("correlations")}))
        unit = np.sqrt(np.outer(np.diag(m.G), np.diag(m.G)))
        write("residuals", pair_table(m.traits, "TRAIT", {"RG": m.G / unit, "RG_MODEL": m.G / unit - solution.at_full["residuals"],
                                                          "RESIDUAL": solution.at_full["residuals"], "SE": solution.se("residuals")}))
        write_model(paths["model"], as_model(solution, route_status("fit", ("factor",))), overwrite=True)
        log.info(f"wrote {paths['model']}")
