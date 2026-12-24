"""Functions of the parameters of one or several models, with jackknife and between-block standard errors
(``summit report MODEL --function NAME=EXPR``), like lincom and nlcom in Stata.

An expression holds numbers, parameter names, group elements, + - * / ** with parentheses, unary minus, and the
functions sqrt, log, exp and abs:

    h2                                       a parameter
    omega['age', 'age']                      an element of a group, by its labels
    omega[1, 1]                              the same element by position, counted from 0
    G['a', 'b'] / sqrt(G['a', 'a'] * G['b', 'b'])
    men.h2 - women.h2                        parameters of the models given as --model LABEL=PATH

The function is evaluated on the estimates and on every delete-one replicate. Its jackknife variance is the
size-weighted delete-one formula of core.jackknife over the blocks of the models. Models whose blocks match (same
fingerprint and weights, or the same file) pair their replicates block by block; the jackknife variances of models
with different blocks add, as for independent fits. Each model with a between-block covariance C adds g' C g, with g
the central-difference gradient of the function in that model's parameters (exact for linear functions); the
between-block terms of different models are taken as independent. P values and intervals use Student t with
n_eff - 1 degrees of freedom; for independent fits, the Welch-Satterthwaite degrees of freedom of the jackknife parts.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Sequence

import numpy as np
from scipy import stats

from .io import atomic_path
from .jackknife import delete_one
from .model import ADDED_TERMS, Model, ModelError, pairable

FUNCTIONS = {"sqrt": np.sqrt, "log": np.log, "exp": np.exp, "abs": np.abs}
LEVEL = 0.95
_FUNCTION_NAME = re.compile(r"[A-Za-z0-9_.\-]+\Z")
_LABEL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ALLOWED = ("numbers, parameter names, group elements such as omega['age', 'age'], + - * / ** and parentheses, "
            "unary minus, and sqrt, log, exp, abs")
_OPERATORS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}


class ExpressionError(ValueError):
    """An expression that cannot be evaluated; the message says what to change."""


def parse_assignment(text: str, option: str = "--function") -> tuple[str, str]:
    """NAME and EXPR of ``NAME=EXPR``."""
    name, sep, expr = str(text).partition("=")
    name, expr = name.strip(), expr.strip()
    if not sep or not name or not expr:
        raise ExpressionError(f"{option} {text!r}: write NAME=EXPRESSION, for example h2_70='omega[0, 0]'")
    if not _FUNCTION_NAME.match(name):
        raise ExpressionError(f"{option} {text!r}: the name may hold letters, digits, _, . and -")
    return name, expr


def parse_model_option(text: str) -> tuple[str, str]:
    """LABEL and PATH of ``--model LABEL=PATH``."""
    label, sep, path = str(text).partition("=")
    if not sep or not _LABEL.match(label.strip()) or not path.strip():
        raise ExpressionError(f"--model {text!r}: write LABEL=PATH with a label of letters, digits and _, for "
                              "example men=fits/men.model.npz")
    return label.strip(), path.strip()


@dataclass(frozen=True)
class Function:
    """A compiled expression. ``parameters`` maps each model it uses to the parameter indices it reads."""

    name: str
    text: str
    tree: tuple
    parameters: dict

    @property
    def models(self) -> list[int]:
        return sorted(self.parameters)

    def __call__(self, thetas: Sequence[np.ndarray]) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.asarray(_evaluate(self.tree, thetas), dtype=np.float64)


def _evaluate(node: tuple, thetas: Sequence[np.ndarray]):
    kind = node[0]
    if kind == "number":
        return node[1]
    if kind == "terms":
        _, model, terms = node
        values = np.asarray(thetas[model])[..., list(terms)]
        return values[..., 0] if len(terms) == 1 else values.sum(axis=-1)
    if kind == "binary":
        return _OPERATORS[node[1]](_evaluate(node[2], thetas), _evaluate(node[3], thetas))
    if kind == "negative":
        return np.negative(_evaluate(node[1], thetas))
    if kind == "call":
        return FUNCTIONS[node[1]](_evaluate(node[2], thetas))
    raise AssertionError(kind)


class _Compiler:
    def __init__(self, text: str, models: Sequence[Model], labels: Sequence[str | None]) -> None:
        self.text = text
        self.models = list(models)
        self.labels = list(labels)
        self.used: dict[int, set] = {}

    def fail(self, message: str) -> None:
        raise ExpressionError(f"{self.text!r}: {message}")

    def model_of(self, label: str | None) -> int:
        if label is None:
            if None in self.labels:
                return self.labels.index(None)
            named = ", ".join(x for x in self.labels if x)
            self.fail(f"name the model of each parameter as LABEL.NAME (the models are {named})")
        if label not in self.labels:
            named = ", ".join(x for x in self.labels if x)
            self.fail(f"no model labeled {label!r}; " + (f"the labels given with --model are {named}" if named else
                                                       "give it with --model LABEL=PATH"))
        return self.labels.index(label)

    def terms(self, m: int, terms) -> tuple:
        terms = tuple(int(t) for t in terms)
        self.used.setdefault(m, set()).update(terms)
        return ("terms", m, terms)

    def parameter(self, m: int, name: str) -> tuple:
        model = self.models[m]
        if name in model.groups:
            self.fail(f"{name} is a group; give an element, such as {name}[{', '.join(['0'] * len(model.groups[name].shape))}]")
        if name in model.parameters:
            return self.terms(m, (model.parameters.index(name),))
        if name in FUNCTIONS:
            self.fail(f"{name} is a function; write {name}(...)")
        if self.labels[m] is None and name in self.labels:
            self.fail(f"{name} is a model label; write {name}.NAME")
        shown = ", ".join(model.parameters[:8]) + (", ..." if model.parameters[8:] else "")
        groups = f"; groups: {', '.join(model.groups)}" if model.groups else ""
        self.fail(f"no parameter {name!r} (parameters: {shown}{groups}); summit report MODEL lists them all")

    def target(self, node: ast.AST) -> tuple[int, str]:
        """The model and name of a Name or LABEL.NAME node."""
        if isinstance(node, ast.Name):
            return self.model_of(None), node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return self.model_of(node.value.id), node.attr
        self.fail(f"{ast.unparse(node)} is not allowed; use {_ALLOWED}")

    def subscript(self, node: ast.Subscript) -> tuple:
        m, name = self.target(node.value)
        model = self.models[m]
        if name not in model.groups:
            groups = ", ".join(model.groups) or "none"
            self.fail(f"{name} is not a group of the model (groups: {groups})")
        group = model.groups[name]
        items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        keys = []
        for item in items:
            if (isinstance(item, ast.Constant) and isinstance(item.value, (int, str))
                    and not isinstance(item.value, bool)):
                keys.append(item.value)
            else:
                self.fail(f"subscripts of {name} are labels in quotes or positions from 0, not {ast.unparse(item)}")
        try:
            position = group.position(keys, name)
        except ModelError as error:
            self.fail(str(error))
        terms = group.terms(position)
        if terms.size == 0:
            self.fail(f"{name}[{', '.join(repr(k) for k in keys)}] is not a parameter of the model")
        return self.terms(m, terms)

    def compile(self, node: ast.AST) -> tuple:
        if isinstance(node, ast.Expression):
            return self.compile(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return ("number", float(node.value))
            self.fail(f"{ast.unparse(node)} is not allowed; text is only for group labels, as omega['age', 'age']")
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _OPERATORS:
                self.fail(f"the operator in {ast.unparse(node)} is not allowed; use + - * / **")
            return ("binary", type(node.op), self.compile(node.left), self.compile(node.right))
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return ("negative", self.compile(node.operand))
            if isinstance(node.op, ast.UAdd):
                return self.compile(node.operand)
            self.fail(f"{ast.unparse(node)} is not allowed; use {_ALLOWED}")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS):
                self.fail(f"{ast.unparse(node.func)}() is not available; the functions are "
                          f"{', '.join(FUNCTIONS)}")
            if len(node.args) != 1 or node.keywords:
                self.fail(f"{node.func.id} takes one argument")
            return ("call", node.func.id, self.compile(node.args[0]))
        if isinstance(node, (ast.Name, ast.Attribute)):
            return self.parameter(*self.target(node))
        if isinstance(node, ast.Subscript):
            return self.subscript(node)
        self.fail(f"{ast.unparse(node)} is not allowed; use {_ALLOWED}")


def compile_function(name: str, text: str, models: Sequence[Model], labels: Sequence[str | None]) -> Function:
    """Compile EXPR for the models (``labels``: the --model label of each, None for the model given as FILE)."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as error:
        raise ExpressionError(f"{text!r} is not a valid expression ({error.msg}); use {_ALLOWED}") from None
    compiler = _Compiler(text, models, labels)
    compiled = compiler.compile(tree)
    if not compiler.used:
        raise ExpressionError(f"{text!r} uses no parameter of a model")
    return Function(name, text, compiled, {m: tuple(sorted(v)) for m, v in compiler.used.items()})


# ------------------------------------------------------------------------------------------------- statistics
def block_sets(models: Sequence[Model], members: Sequence[int]) -> list[list[int]]:
    """Members (indices into models) grouped so that models in one set pair their replicates."""
    sets: list[list[int]] = []
    for i in members:
        for s in sets:
            j = s[0]
            same_file = (models[i].path and models[j].path
                         and os.path.realpath(models[i].path) == os.path.realpath(models[j].path))
            if same_file or pairable(models[i], models[j]):
                s.append(i)
                break
        else:
            sets.append([i])
    return sets


def _gradient(function: Function, models: Sequence[Model], m: int, ix: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Central-difference gradient of the function in parameters ``ix`` of model m, at the estimates."""
    base = models[m].estimate
    k = ix.size
    rows = np.repeat(base[None, :], 2 * k, axis=0)
    rows[np.arange(k), ix] += steps
    rows[k + np.arange(k), ix] -= steps
    thetas = [np.broadcast_to(model.estimate, (2 * k, model.n_parameters)) for model in models]
    thetas[m] = rows
    values = function(thetas).reshape(2 * k)
    return (values[:k] - values[k:]) / (2.0 * steps)


def evaluate(function: Function, models: Sequence[Model], names: Sequence[str], *, level: float = LEVEL) -> dict:
    """Estimate, SE (jackknife and between-block parts), n_eff, degrees of freedom, t-based P value and interval of a
    function. ``names``: how to call each model in notes."""
    estimate = float(function([m.estimate for m in models]))
    sets = block_sets(models, function.models)
    notes = []
    var_parts, df_parts, n_eff_parts = [], [], []
    left_out = 0
    for s in sets:
        reference = models[s[0]]
        B = reference.n_blocks
        thetas = [np.broadcast_to(m.estimate, (B, m.n_parameters)) for m in models]
        for i in s:
            thetas[i] = models[i].replicates
        values = function(thetas).reshape(B)
        result = delete_one(np.array([estimate]), values[:, None], reference.block_weights)
        var_parts.append(float(result.covariance[0, 0]))
        df_parts.append(result.df)
        n_eff_parts.append(result.n_eff)
        dropped = int(np.sum(~np.isfinite(values)))
        left_out += dropped
        if dropped:
            notes.append(f"{dropped} of {B} replicates of {', '.join(names[i] for i in s)} gave no finite value and "
                         "were left out")
        advice = result.advice()
        if advice and np.isfinite(result.n_eff):
            notes.append(advice)
    # Covariances the fits add to their jackknives, by name (summit.core.model.ADDED_TERMS): each adds g' C g.
    var_added: dict[str, float] = {}
    with_added: dict[str, list[str]] = {}
    for m in function.models:
        for term, cross in models[m].added.items():
            if term == "crossblock":            # positive semidefinite: its diagonal sets the steps
                ix = np.array([k for k in function.parameters[m] if cross[k, k] > 0], dtype=np.int64)
                if ix.size == 0:
                    continue
                steps = 1e-4 * np.sqrt(np.diag(cross)[ix])
            else:                               # may have negative diagonal entries (person-level cross terms)
                ix = np.array([k for k in function.parameters[m] if np.any(cross[k] != 0)], dtype=np.int64)
                if ix.size == 0:
                    continue
                scale = np.abs(np.diag(models[m].covariance())[ix])
                steps = 1e-4 * np.sqrt(np.where(scale > 0, scale, 1e-8 * np.maximum(1.0, models[m].estimate[ix] ** 2)))
            g = _gradient(function, models, m, ix, steps)
            var_added[term] = var_added.get(term, 0.0) + float(g @ cross[np.ix_(ix, ix)] @ g)
            with_added.setdefault(names[m], []).append(term)
    var_cb = var_added.get("crossblock", 0.0)          # se_between_block: the between-block term alone
    var_all = float(sum(var_added.values()))           # every added term, in se
    var_jk = float(np.sum(var_parts))
    se_jk = float(np.sqrt(var_jk)) if var_jk >= 0 else float("nan")
    se_cb = float(np.sqrt(var_cb)) if var_cb >= 0 else float("nan")
    se = float(np.sqrt(var_jk + var_all)) if var_jk + var_all >= 0 else float("nan")
    if len(sets) == 1:
        df = df_parts[0]
    else:
        denominator = sum(v * v / d for v, d in zip(var_parts, df_parts))
        df = var_jk * var_jk / denominator if denominator > 0 else min(df_parts)
        df = max(float(df), 1.0)
    if var_jk > 0 and 0 < var_jk + var_all < var_jk:
        # Added terms that lower the variance (person-level cross terms, the normalization term) are nearly fixed,
        # so the jackknife's noise sits on a smaller total (summit.context.normalization_term.degrees_of_freedom).
        df = max(float(df) * ((var_jk + var_all) / var_jk) ** 2, 1.0)
    n_eff = float(min(n_eff_parts))
    if len(sets) == 1 and len(sets[0]) > 1:
        blocks = "paired by block (" + ", ".join(names[i] for i in sets[0]) + ")"
    elif len(sets) == 1:
        blocks = "one fit"
    else:
        blocks = "independent fits (" + " | ".join(", ".join(names[i] for i in s) for s in sets) + ")"
        notes.insert(0, "the SE assumes independent fits, because their jackknife blocks differ or are not recorded")
    for fit_name, terms in with_added.items():
        if terms == ["crossblock"]:
            notes.append(f"between-block term of {fit_name} included")
        else:
            notes.append(f"added terms of {fit_name} included ("
                         + ", ".join(ADDED_TERMS.get(t, t) for t in terms) + ")")
    with np.errstate(all="ignore"):
        t = estimate / se if se > 0 else float("nan")
        p = float(2.0 * stats.t.sf(abs(t), df)) if np.isfinite(t) else float("nan")
        half = float(stats.t.ppf(0.5 + level / 2.0, df) * se)
    total = sum(models[s[0]].n_blocks for s in sets)
    return {"name": function.name, "expression": function.text, "estimate": estimate, "se": se,
            "se_jackknife": se_jk, "se_between_block": se_cb, "n_eff": n_eff, "df": float(df), "t": t, "p": p,
            "ci_low": estimate - half, "ci_high": estimate + half, "replicates_used": total - left_out,
            "replicates": total, "blocks": blocks, "note": "; ".join(dict.fromkeys(notes))}


# ------------------------------------------------------------------------------------------------------ tables
COLUMNS = ("name", "expression", "estimate", "se", "se_jackknife", "se_between_block", "n_eff", "df", "t", "p",
           "ci_low", "ci_high", "replicates_used", "replicates", "blocks", "note")


def format_value(x) -> str:
    if isinstance(x, float):
        return "nan" if not np.isfinite(x) else f"{x:.6g}"
    return str(x)


def write_table(path: str | os.PathLike, rows: Sequence[dict], *, first: Sequence[str] = (),
                overwrite: bool = False) -> Path:
    """Write the rows of ``evaluate`` as a tab-separated table, atomically; ``first`` names further columns to put first."""
    columns = (*first, *COLUMNS)
    with atomic_path(path, exclusive=not overwrite) as tmp, open(tmp, "w", encoding="utf-8") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            handle.write("\t".join(repr(float(row[c])) if isinstance(row[c], float) and np.isfinite(row[c])
                                   else format_value(row[c]).replace("\t", " ") for c in columns) + "\n")
    return Path(path)
