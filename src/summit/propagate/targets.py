"""Target phenotypes: functions of one or more measured traits whose genetic covariance is predicted.

A target is built on the target sample (the people of its GWAS) and keeps its map fixed: the rank map of the quantile target,
the cut-off of a threshold, the reference sample of a rank-normal transform. ``bind(rows)`` gives the function that the loadings
differentiate, for the people ``rows`` of the target sample:

  quantile          the 11 rank functions of ``summit.quantile`` (scale-free definition: ranks within groups by single year of
                    age), evaluated through the within-stratum distribution function of the target sample
  threshold:T       1 if the value is above T
  transform:SCALE   the value on another scale (raw, log, log1p, boxcox:LAM, irnt)
  derived:EXPR      the value of an expression of the traits, for example ``weight / height ** 2``

``value`` (an expression, default the single trait) is what quantile, threshold and transform apply to.
"""
from __future__ import annotations

import ast

import numpy as np
from scipy.stats import norm

from ..quantile.phenotypes import LEVELS, SUFFIXES, phenotype_names, scale_free_phenotypes
from .scales import Scale

FUNCTIONS = {"log": np.log, "exp": np.exp, "sqrt": np.sqrt, "log1p": np.log1p, "abs": np.abs}
_BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
_UNARY = {ast.USub: np.negative, ast.UAdd: np.positive}


class Expression:
    """An arithmetic expression of trait names: numbers, + - * / **, unary minus and log, exp, sqrt, log1p, abs."""

    def __init__(self, text, traits):
        self.text = str(text)
        self.traits = list(traits)
        try:
            self.tree = ast.parse(self.text, mode="eval").body
        except SyntaxError as error:
            raise ValueError(f"cannot parse the expression {self.text!r}") from error
        self.used = sorted(self._check(self.tree))

    def _check(self, node):
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return self._check(node.left) | self._check(node.right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return self._check(node.operand)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return set()
        if isinstance(node, ast.Name):
            if node.id not in self.traits:
                raise ValueError(f"{self.text!r}: {node.id!r} is not one of the traits {self.traits}")
            return {node.id}
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS
                and len(node.args) == 1 and not node.keywords):
            return self._check(node.args[0])
        raise ValueError(f"{self.text!r}: only numbers, trait names, + - * / **, and {', '.join(FUNCTIONS)} are allowed")

    def __call__(self, V):
        V = np.asarray(V, dtype=float)
        cols = {t: V[:, k] for k, t in enumerate(self.traits)}

        def ev(node):
            if isinstance(node, ast.BinOp):
                return _BINARY[type(node.op)](ev(node.left), ev(node.right))
            if isinstance(node, ast.UnaryOp):
                return _UNARY[type(node.op)](ev(node.operand))
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.Name):
                return cols[node.id]
            return FUNCTIONS[node.func.id](ev(node.args[0]))
        with np.errstate(all="ignore"):
            out = ev(self.tree)
        return np.broadcast_to(np.asarray(out, dtype=float), (V.shape[0],)).copy()


def value_function(value, traits):
    """The value a target applies to: an expression of the traits, or (``value`` None) the single trait."""
    if value is None:
        if len(traits) != 1:
            raise ValueError("with several traits, give the value (an expression of the traits)")
        return lambda V: np.asarray(V, dtype=float)[:, 0]
    return Expression(value, traits)


class RankMap:
    """Within-stratum distribution functions of a trait (on any monotone scale; ranks do not depend on it).
    u(y, s) is the interpolated position (rank - 0.5) / n_s, with mid-ranks at ties."""

    def __init__(self, y, strata, min_stratum=1000):
        y = np.asarray(y, dtype=float)
        strata = np.asarray(strata)
        if y.shape != strata.shape or not np.isfinite(y).all():
            raise ValueError("the rank map needs finite values and one stratum label per value")
        self.labels = np.unique(strata)
        self.tab = {}
        for s in self.labels:
            v = np.sort(y[strata == s])
            n = len(v)
            if n < min_stratum:
                raise ValueError(f"a stratum holds {n} people; at least {min_stratum} are needed for a 1% tail")
            uv, idx, cnt = np.unique(v, return_index=True, return_counts=True)
            self.tab[s] = (uv, (idx + cnt / 2.0) / n, n)       # (mid-rank - 0.5) / n, mid-rank = idx + (cnt + 1) / 2

    def positions(self, y, sidx):
        """Positions u of values ``y`` of people whose strata are indexed by ``sidx`` (``stratum_index``)."""
        out = np.empty(len(y))
        for s, ix in sidx.items():
            uv, u, n = self.tab[s]
            out[ix] = np.interp(y[ix], uv, u) if len(uv) > 1 else u[0]
        return out


def stratum_index(strata):
    """dict label -> indices of the people in that stratum."""
    strata = np.asarray(strata)
    o = np.argsort(strata, kind="stable")
    lab, st = np.unique(strata[o], return_index=True)
    return {lb: o[a:b] for lb, a, b in zip(lab, st, list(st[1:]) + [len(o)])}


def psi_from_u(u):
    """The 11 rank functions (order of ``summit.quantile.phenotypes.SUFFIXES``) at rank positions u in (0, 1); indicators as
    0/1 floats."""
    u = np.clip(u, 1e-9, 1 - 1e-9)
    z = norm.ppf(u)
    out = {"z": z}
    for nm, k in LEVELS:
        out[nm] = (u < k).astype(float) if nm.startswith("lo") else (u > 1 - k).astype(float)
    out["hz2"] = (z ** 2 - 1) / np.sqrt(2.0)
    out["hz3"] = (z ** 3 - 3 * z) / np.sqrt(6.0)
    out["expz"] = np.exp(z)
    return [out[s] for s in SUFFIXES]


class Target:
    """Base class. ``names``: target phenotypes; ``phenotypes``: their values on the target sample (P arrays), used for the
    standardization; ``bind(rows)``: function (n_rows, K) measured values -> list of P arrays."""

    kind = ""
    spec = ""
    names: list
    info: dict

    def phenotypes(self):
        raise NotImplementedError

    def bind(self, rows):
        raise NotImplementedError


class QuantileTarget(Target):
    """The 11 rank functions of the value within strata of the target sample (scale-free definition of ``summit.quantile``:
    ranks within ``groups`` by single year of ``age``, end years pooled, ties ordered at random with ``seed`` and ``name``).
    The phenotypes used for the standardization are exactly those of ``summit quantile phenotypes``; the loadings use the
    within-stratum distribution function with mid-ranks at ties, which is their average over tie orders."""

    kind = "quantile"

    def __init__(self, V, value, *, name, age=None, groups=None, seed=20261214):
        self.value = value
        y = value(V)
        if not np.isfinite(y).all():
            raise ValueError("the value is not finite for every person of the target sample")
        self.ph, strata, info = scale_free_phenotypes(y, name=name, age=age, groups=groups, seed=seed)
        self.strata = np.zeros(len(y), dtype=np.int64) if strata is None else np.asarray(strata)
        self.rmap = RankMap(y, self.strata)
        self.names = phenotype_names(name)
        self.spec = "quantile"
        self.info = {"n_strata": int(len(self.rmap.labels)), **{k: v for k, v in info.items() if k != "definition"}}

    def phenotypes(self):
        return [self.ph[s] for s in SUFFIXES]

    def bind(self, rows):
        sidx = stratum_index(self.strata[np.asarray(rows)])
        return lambda V: psi_from_u(self.rmap.positions(self.value(V), sidx))


class ThresholdTarget(Target):
    kind = "threshold"

    def __init__(self, V, value, *, name, cut):
        self.value = value
        self.cut = float(cut)
        cut = str(cut).strip()
        self.y = value(V)
        self.names = [f"{name}_gt{cut}"]
        self.spec = f"threshold:{cut}"
        self.info = {"fraction_above": float(np.mean(self.y > self.cut))}
        if not 0 < self.info["fraction_above"] < 1:
            raise ValueError(f"no one or everyone of the target sample is above {cut}")

    def phenotypes(self):
        return [(self.y > self.cut).astype(float)]

    def bind(self, rows):
        return lambda V: [(self.value(V) > self.cut).astype(float)]


class TransformTarget(Target):
    kind = "transform"

    def __init__(self, V, value, *, name, scale):
        self.value = value
        self.y = value(V)
        ok = Scale.parse(scale, ref=self.y)
        if not ok.valid(self.y).all():
            raise ValueError(f"the {scale} scale is not defined for every person of the target sample")
        self.scale = ok
        self.names = [f"{name}_{ok.label.replace(':', '')}"]
        self.spec = f"transform:{ok.label}"
        self.info = {}

    def phenotypes(self):
        return [self.scale.to(self.y)]

    def bind(self, rows):
        return lambda V: [self.scale.to(self.value(V))]


class DerivedTarget(Target):
    kind = "derived"

    def __init__(self, V, expression, *, name):
        self.value = expression
        self.y = expression(V)
        if not np.isfinite(self.y).all():
            raise ValueError(f"{expression.text!r} is not finite for every person of the target sample")
        self.names = [name]
        self.spec = f"derived:{expression.text}"
        self.info = {}

    def phenotypes(self):
        return [self.y]

    def bind(self, rows):
        return lambda V: [self.value(V)]


def make_target(spec, V, traits, *, name, value=None, age=None, groups=None, seed=20261214):
    """A target from its specification (``quantile``, ``threshold:T``, ``transform:SCALE``, ``derived:EXPR``) on the target
    sample ``V`` (n x K measured values of ``traits``)."""
    spec = str(spec).strip()
    if spec.startswith("derived:"):
        if value is not None:
            raise ValueError("derived:EXPR is the value itself; do not also give a value")
        return DerivedTarget(V, Expression(spec.split(":", 1)[1], traits), name=name)
    fn = value_function(value, traits)
    if spec == "quantile":
        return QuantileTarget(V, fn, name=name, age=age, groups=groups, seed=seed)
    if spec.startswith("threshold:"):
        return ThresholdTarget(V, fn, name=name, cut=spec.split(":", 1)[1])
    if spec.startswith("transform:"):
        return TransformTarget(V, fn, name=name, scale=spec.split(":", 1)[1])
    raise ValueError(f"unknown target {spec!r}: quantile, threshold:T, transform:SCALE or derived:EXPR")
