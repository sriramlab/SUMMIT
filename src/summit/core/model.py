"""The model file: one fit, with what is needed to use it without refitting (``OUT.model.npz``).

A model is a vector of p parameters: the full-data estimate, the estimates without each jackknife block (delete-one
replicates, B x p) with the weight of each block, optionally named covariances that a fit adds to its jackknife
(p x p each, ``ADDED_TERMS``), and named groups that rebuild structured arrays from the flat vector, such as Omega over
the context features, Psi, or a genetic covariance matrix over traits. ``propagate`` and ``report`` read this file.

The file is one .npz holding the arrays and the header, a JSON object stored as a string array so that it reads with
``allow_pickle=False``. The header is the standard SUMMIT file header (kind ``model``) with:

- keywords and status: the components of the fit and the status of their combination;
- parameters: the names of the p parameters (Python identifiers, unique);
- groups: name -> axes (labels of each axis), axis_names, index, role and component. ``index`` has the shape of the
  group plus one axis of terms: each element of the group is the sum of the parameters listed in its terms (-1 pads),
  and an element without terms is not a parameter of the model. Omega summed over SNP classes is a group with one term
  per class; the group with role ``genetic covariance`` is the one ``propagate`` reads;
- traits, features and classes: the names of the traits, of the context features (the basis, intercept first) and of
  the SNP classes;
- sample: aggregate summary of the people where known (N, context moments, residual SD); counts: the counts of people
  that ``report --release-check`` compares with its minimum;
- blocks: the jackknife block definition (number, rule, sizes, labels, the weights used and where they come from, the
  fingerprint of the SNP axis when known, else null, and the fingerprint of the whole definition);
- source: what the model was made from; notes: caveats in plain words;
- arrays: the shape of every array.

Arrays: ``estimate`` (p), ``replicates`` (B, p), ``block_weights`` (B, summing to one), the added covariances, and
extra named arrays ``extra_NAME`` (for example the normal equations of the fit). The added covariances are variance
terms that the delete-one jackknife does not capture, each p x p and added to the jackknife covariance:

- ``crossblock``: the between-block covariance (products of SNP effects across blocks; summit.context.
  crossblock_signal and the PCGC equivalent);
- ``person_level``: the person-level covariance of a G×E fit (summit.context.person_level), the same-person variance
  of the N×E (residual) moments and its covariance with the genetic moments, which the jackknife holds fixed;
- ``probe``: the variance the reference's random probe vectors add (summit.ldscore.generalized_gxe_probe_noise).

Schema 2 stores each as ``added_NAME``. Schema 1 had one slot, ``crossblock``; a model whose only added term is the
between-block covariance (or that has none) is still written as schema 1, so such files are unchanged, and schema-1
files read as ``added = {"crossblock": ...}``.

Two models whose block fingerprints and weights agree used the same blocks of the same SNP axis, so their replicates
pair block by block (``pairable``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence, TextIO
import zipfile

import numpy as np

from .io import SHAREABLE, atomic_path, dumps_json, loads_json, make_header
from .jackknife import JackknifeResult, delete_one

KIND = "model"
SCHEMA = 2                  # the newest schema read and written: named added covariances (added_NAME)
SCHEMA_CROSSBLOCK_ONLY = 1  # one added slot, ``crossblock``; what a model with no other added term is written as
ADDED_PREFIX = "added_"
# The added covariance terms SUMMIT forms, in the order they are summed and shown, with how reports name them.
ADDED_TERMS = {"crossblock": "between-block", "person_level": "person-level", "probe": "probe (random vectors)",
               "normalization": "normalization"}
SUFFIX = ".model.npz"
GENETIC_COVARIANCE = "genetic covariance"
WEIGHT_RULES = ("sizes", "equal")
EXTRA_PREFIX = "extra_"
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_HEADER_KEYS = ("keywords", "status", "parameters", "groups", "traits", "features", "classes", "sample", "counts",
                "blocks", "source", "notes", "arrays")
_BLOCK_KEYS = ("n_blocks", "rule", "sizes", "labels", "n_snps", "weights", "weights_source", "snp_axis",
               "fingerprint")


class ModelError(ValueError):
    """A model file or model that does not follow the format. The message says what is wrong."""


def model_path(out: str | os.PathLike) -> Path:
    """OUT.model.npz for an output prefix (a path that already ends in .model.npz is kept)."""
    text = os.fspath(out)
    return Path(text if text.endswith(SUFFIX) else text + SUFFIX)


def given_model(path: str | os.PathLike) -> Path:
    """The model file that an option names: the file itself, or OUT.model.npz of the prefix OUT of the command that wrote it."""
    return Path(path) if os.path.isfile(path) else model_path(path)


def identifier(*parts: object) -> str:
    """A parameter or group name made from labels: characters other than letters, digits and _ become _."""
    text = "_".join(str(p) for p in parts if str(p) != "")
    text = re.sub(r"[^A-Za-z0-9_]", "_", text) or "p"
    return text if not text[0].isdigit() else "p" + text


def unique_identifiers(names: Sequence[str]) -> list[str]:
    """``identifier`` of each name, with _2, _3, ... added where two names would become the same."""
    out, seen = [], set()
    for name in names:
        base = identifier(name)
        candidate, k = base, 1
        while candidate in seen:
            k += 1
            candidate = f"{base}_{k}"
        seen.add(candidate)
        out.append(candidate)
    return out


# ------------------------------------------------------------------------------------------------------- blocks
def _fingerprint(definition: Mapping[str, Any]) -> str | None:
    if not definition.get("snp_axis"):
        return None
    keys = ("snp_axis", "n_snps", "n_blocks", "rule", "sizes", "labels", "weights")
    return hashlib.sha256(dumps_json({k: definition.get(k) for k in keys}).encode("utf-8")).hexdigest()


def block_definition(n_blocks: int, *, weights: str = "sizes", sizes: Sequence[float] | None = None,
                     labels: Sequence[str] | None = None, rule: str = "unknown", n_snps: int | None = None,
                     snp_axis: str | None = None, weights_source: str = "") -> tuple[dict, np.ndarray]:
    """The header entry of a jackknife block definition, and the block weights it implies.

    ``weights="sizes"``: each block weighs its share of the SNPs (SUMMIT's size-weighted delete-one jackknife), which
    needs ``sizes``. ``"equal"``: every block weighs 1/B, for fits whose own jackknife is unweighted. ``snp_axis`` is a
    fingerprint of the SNP axis the blocks are defined on (for example a SHA-256 of the variant table); without it the
    replicates of this model never pair with another model's.
    """
    n_blocks = int(n_blocks)
    if n_blocks < 2:
        raise ModelError(f"a model needs at least two jackknife blocks, not {n_blocks}")
    if weights not in WEIGHT_RULES:
        raise ModelError(f"block weights must be {' or '.join(WEIGHT_RULES)}, not {weights!r}")
    size_list = None if sizes is None else [float(x) for x in np.asarray(sizes, dtype=np.float64).ravel()]
    if size_list is not None:
        size_list = [int(x) if float(x).is_integer() else x for x in size_list]
        if len(size_list) != n_blocks:
            raise ModelError(f"{len(size_list)} block sizes for {n_blocks} blocks")
    if weights == "sizes":
        if size_list is None:
            raise ModelError("weights='sizes' needs the block sizes")
        w = np.asarray(size_list, dtype=np.float64)
        if not np.all(np.isfinite(w)) or np.any(w < 0) or np.count_nonzero(w) < 2:
            raise ModelError("block sizes must be finite, not negative, with at least two blocks above zero")
        w = w / w.sum()
    else:
        w = np.full(n_blocks, 1.0 / n_blocks)
    definition = {
        "n_blocks": n_blocks,
        "rule": str(rule),
        "sizes": size_list,
        "labels": None if labels is None else [str(x) for x in labels],
        "n_snps": None if n_snps is None else int(n_snps),
        "weights": weights,
        "weights_source": str(weights_source),
        "snp_axis": None if snp_axis is None else str(snp_axis),
    }
    definition["fingerprint"] = _fingerprint(definition)
    return definition, w


def pairable(a: "Model", b: "Model") -> bool:
    """True when two models used the same blocks of the same SNP axis with the same weights, so their replicates
    can be paired block by block."""
    fa, fb = a.blocks.get("fingerprint"), b.blocks.get("fingerprint")
    return bool(fa and fa == fb and a.n_blocks == b.n_blocks
                and np.allclose(a.block_weights, b.block_weights, rtol=1e-12, atol=0.0))


# ------------------------------------------------------------------------------------------------------- groups
@dataclass(frozen=True)
class Group:
    """An array rebuilt from the parameters: element e is the sum of the parameters ``index[e]`` (-1 pads)."""

    axes: tuple
    index: np.ndarray
    axis_names: tuple = ()
    role: str = ""
    component: str = ""

    def __post_init__(self) -> None:
        axes = tuple(tuple(str(x) for x in axis) for axis in self.axes)
        index = np.asarray(self.index)
        if index.dtype.kind not in "iu":
            raise ModelError("a group index must hold integers")
        index = index.astype(np.int64)
        shape = tuple(len(a) for a in axes)
        if index.shape == shape:
            index = index[..., None]
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "axis_names", tuple(str(x) for x in self.axis_names))

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(a) for a in self.axes)

    def validate(self, name: str, n_parameters: int) -> None:
        if not _IDENTIFIER.match(name):
            raise ModelError(f"group name {name!r} is not an identifier (letters, digits and _)")
        if not self.axes or any(len(a) == 0 for a in self.axes):
            raise ModelError(f"group {name}: every axis needs at least one label")
        for d, axis in enumerate(self.axes):
            if len(set(axis)) != len(axis):
                raise ModelError(f"group {name}: axis {d} repeats a label")
        if self.axis_names and len(self.axis_names) != len(self.axes):
            raise ModelError(f"group {name}: {len(self.axis_names)} axis names for {len(self.axes)} axes")
        if self.index.shape[:-1] != self.shape or self.index.ndim != len(self.axes) + 1 or self.index.shape[-1] < 1:
            raise ModelError(f"group {name}: index has shape {self.index.shape}, expected {self.shape} plus a terms axis")
        if np.any(self.index < -1) or np.any(self.index >= n_parameters):
            raise ModelError(f"group {name}: index refers to parameters outside 0..{n_parameters - 1}")

    def values(self, theta: np.ndarray) -> np.ndarray:
        """The group's array from parameter vectors theta (..., p): (..., *shape), NaN where an element has no term."""
        theta = np.asarray(theta, dtype=np.float64)
        valid = self.index >= 0
        gathered = theta[..., np.where(valid, self.index, 0)]
        out = np.where(valid, gathered, 0.0).sum(axis=-1)
        empty = ~valid.any(axis=-1)
        if empty.any():
            out = np.where(empty, np.nan, out)
        return np.ascontiguousarray(out)

    def position(self, keys: Sequence[object], name: str = "group") -> tuple[int, ...]:
        """The element of integer positions or labels ``keys`` (one per axis)."""
        if len(keys) != len(self.axes):
            raise ModelError(f"{name} has {len(self.axes)} axes; give {len(self.axes)} subscripts, not {len(keys)}")
        out = []
        for d, (key, axis) in enumerate(zip(keys, self.axes)):
            if isinstance(key, (bool, np.bool_)):
                raise ModelError(f"{name}: subscripts are labels or integers")
            if isinstance(key, (int, np.integer)):
                if not 0 <= int(key) < len(axis):
                    raise ModelError(f"{name}: position {key} is outside 0..{len(axis) - 1} on axis {d}")
                out.append(int(key))
            elif isinstance(key, str):
                if key not in axis:
                    shown = ", ".join(axis[:12]) + (" ..." if len(axis) > 12 else "")
                    raise ModelError(f"{name}: no label {key!r} on axis {d} (labels: {shown})")
                out.append(axis.index(key))
            else:
                raise ModelError(f"{name}: subscripts are labels or integers")
        return tuple(out)

    def terms(self, position: tuple[int, ...]) -> np.ndarray:
        """Parameter indices summed into one element (empty when the element is not a parameter)."""
        row = self.index[position]
        return row[row >= 0]

    def to_json(self) -> dict:
        return {"axes": [list(a) for a in self.axes], "axis_names": list(self.axis_names), "role": self.role,
                "component": self.component, "index": self.index.tolist()}

    @classmethod
    def from_json(cls, value: Any, name: str) -> "Group":
        if not isinstance(value, dict) or set(value) != {"axes", "axis_names", "role", "component", "index"}:
            raise ModelError(f"group {name}: expected the keys axes, axis_names, role, component and index")
        axes = value["axes"]
        if not isinstance(axes, list) or not all(isinstance(a, list) and all(isinstance(x, str) for x in a)
                                                 for a in axes):
            raise ModelError(f"group {name}: axes must be lists of labels")
        try:
            index = np.asarray(value["index"], dtype=np.int64)
        except (TypeError, ValueError, OverflowError):
            raise ModelError(f"group {name}: index must be a regular array of integers") from None
        if not isinstance(value["role"], str) or not isinstance(value["component"], str):
            raise ModelError(f"group {name}: role and component must be text")
        return cls(axes=tuple(tuple(a) for a in axes), index=index, axis_names=tuple(value["axis_names"]),
                   role=value["role"], component=value["component"])


def matrix_group(labels: Sequence[str], index: np.ndarray, *, axis_name: str, role: str = "",
                 component: str = "") -> Group:
    """A square group over one set of labels (index: (n, n) or (n, n, terms))."""
    labels = tuple(str(x) for x in labels)
    return Group(axes=(labels, labels), index=np.asarray(index), axis_names=(axis_name, axis_name), role=role,
                 component=component)


def genetic_matrix(labels: Sequence[str], components: Sequence[str], G: np.ndarray, replicates: np.ndarray, *,
                   axis_name: str = "trait") -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    """The parameters of a genetic covariance matrix: names, estimates, replicates (B, p) and groups.

    G is (components, n, n) and ``replicates`` (components, B, n, n), symmetric; the parameters are the entries on and
    above the diagonal of every component, less those that are not finite (pairs that were not fitted). The groups are ``G``,
    the component "total", and ``G_<component>`` for the others, with the role genetic covariance."""
    names, estimate, columns, groups = [], [], [], {}
    n = len(labels)
    for c, component in enumerate(components):
        index = np.full((n, n), -1, dtype=np.int64)
        for i in range(n):
            for j in range(i, n):
                if not np.isfinite(G[c, i, j]):
                    continue
                index[i, j] = index[j, i] = len(names)
                names.append(identifier("G", *(() if component == "total" else (component,)), labels[i], labels[j]))
                estimate.append(G[c, i, j])
                columns.append(replicates[c, :, i, j])
        groups["G" if component == "total" else identifier("G", component)] = matrix_group(
            labels, index, axis_name=axis_name, role=GENETIC_COVARIANCE, component=component)
    if not names:
        raise ModelError("the matrix has no finite entry")
    return unique_identifiers(names), np.asarray(estimate, dtype=np.float64), np.column_stack(columns), groups


# ------------------------------------------------------------------------------------------------------- model
@dataclass
class Model:
    parameters: list
    estimate: np.ndarray
    replicates: np.ndarray
    block_weights: np.ndarray
    blocks: dict
    groups: dict = field(default_factory=dict)
    # Covariances added to the jackknife, by name (ADDED_TERMS): name -> p x p.
    added: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    command: str = "fit"
    keywords: list = field(default_factory=list)
    status: str | None = None
    traits: list = field(default_factory=list)
    features: list = field(default_factory=list)
    classes: list = field(default_factory=list)
    sample: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    header: dict = field(default_factory=dict)      # the header as read from a file (empty for a new model)
    path: str | None = None

    @property
    def n_parameters(self) -> int:
        return len(self.parameters)

    @property
    def n_blocks(self) -> int:
        return int(np.asarray(self.replicates).shape[0])

    @property
    def n_eff(self) -> float:
        """Effective number of blocks, 1 / sum of squared weights."""
        w = np.asarray(self.block_weights, dtype=np.float64)
        return float(1.0 / np.sum(w * w))

    def index(self, name: str) -> int:
        try:
            return self.parameters.index(name)
        except ValueError:
            raise KeyError(f"no parameter {name!r}") from None

    def jackknife(self) -> JackknifeResult:
        """Size-weighted delete-one jackknife of every parameter (core.jackknife)."""
        return delete_one(self.estimate, self.replicates, self.block_weights)

    @property
    def crossblock(self) -> np.ndarray | None:
        """The between-block covariance, or None."""
        return self.added.get("crossblock")

    def added_covariance(self, names: Sequence[str] | None = None) -> np.ndarray | None:
        """The sum of the added covariances (all, or those named), None when the model has none of them."""
        parts = [np.asarray(value) for name, value in self.added.items() if names is None or name in names]
        if not parts:
            return None
        total = parts[0]
        for part in parts[1:]:
            total = total + part
        return total

    def covariance(self, names: Sequence[str] | None = None) -> np.ndarray:
        """Jackknife covariance plus the added covariances (all, or those named)."""
        cov = self.jackknife().covariance
        added = self.added_covariance(names)
        return cov if added is None else cov + added

    def standard_errors(self) -> np.ndarray:
        """SEs from :meth:`covariance`; NaN where the added terms make a variance negative (as in a function's SE)."""
        variance = np.diag(self.covariance())
        with np.errstate(invalid="ignore"):
            return np.where(variance >= 0.0, np.sqrt(np.maximum(variance, 0.0)), np.nan)

    def group_values(self, name: str, theta: np.ndarray | None = None) -> np.ndarray:
        return self.groups[name].values(self.estimate if theta is None else theta)

    def genetic_covariance(self, component: str = "total") -> tuple[str, Group]:
        """The group with role ``genetic covariance`` for a component (the one ``propagate`` reads)."""
        found = [(n, g) for n, g in self.groups.items()
                 if g.role == GENETIC_COVARIANCE and (g.component or "total") == component]
        if len(found) != 1:
            have = sorted({g.component or "total" for g in self.groups.values() if g.role == GENETIC_COVARIANCE})
            if not have and self.keywords == ["factor"]:
                raise ModelError(f"{self.path or 'the model'} is a factor model; give the genetic covariance matrix, the --out of summit fit --matrix --write-model")
            if not have:
                raise ModelError("the model has no genetic covariance group (an Omega or a matrix over traits)")
            raise ModelError(f"the model has no genetic covariance for component {component!r}; it has "
                             f"{', '.join(have)}")
        return found[0]

    def validate(self) -> "Model":
        names = self.parameters
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ModelError("parameters must be a non-empty list of names")
        bad = [n for n in names if not _IDENTIFIER.match(n)]
        if bad:
            raise ModelError(f"parameter names must be identifiers (letters, digits and _): {', '.join(bad[:5])}")
        if len(set(names)) != len(names):
            repeated = sorted({n for n in names if names.count(n) > 1})
            raise ModelError(f"parameter names repeat: {', '.join(repeated[:5])}")
        p = len(names)
        self.estimate = _float_array("estimate", self.estimate, (p,))
        self.replicates = _float_array("replicates", self.replicates, None)
        if self.replicates.ndim != 2 or self.replicates.shape[1] != p:
            raise ModelError(f"replicates have shape {self.replicates.shape}, expected (blocks, {p})")
        B = self.replicates.shape[0]
        if B < 2:
            raise ModelError("a model needs replicates of at least two jackknife blocks")
        for label, a in (("estimate", self.estimate), ("replicates", self.replicates)):
            if np.isinf(a).any():
                raise ModelError(f"{label} hold infinite values")
        self.block_weights = _float_array("block_weights", self.block_weights, (B,))
        w = self.block_weights
        if not np.all(np.isfinite(w)) or np.any(w < 0) or np.count_nonzero(w) < 2 or abs(w.sum() - 1.0) > 1e-9:
            raise ModelError("block weights must be finite, not negative, sum to one and weigh at least two blocks")
        if not isinstance(self.added, dict):
            raise ModelError("added covariances must map names to p x p arrays")
        known = [n for n in ADDED_TERMS if n in self.added]
        ordered = {}
        for label in known + [n for n in self.added if n not in ADDED_TERMS]:
            value = self.added[label]
            if not isinstance(label, str) or not _IDENTIFIER.match(label):
                raise ModelError(f"added covariance name {label!r} is not an identifier")
            if value is None:
                continue
            what = ADDED_TERMS.get(label, label)
            value = _float_array(f"{what} covariance", value, (p, p))
            if not np.all(np.isfinite(value)):
                raise ModelError(f"the {what} covariance must be finite")
            scale = max(1.0, float(np.max(np.abs(value))))
            if np.max(np.abs(value - value.T)) > 1e-10 * scale:
                raise ModelError(f"the {what} covariance must be symmetric")
            ordered[label] = value
        self.added = ordered
        if not isinstance(self.groups, dict):
            raise ModelError("groups must map names to groups")
        for name, group in self.groups.items():
            if not isinstance(group, Group):
                raise ModelError(f"group {name} is not a Group")
            group.validate(name, p)
            if name in names:
                raise ModelError(f"{name} names both a group and a parameter")
        if not isinstance(self.extra, dict):
            raise ModelError("extra arrays must map names to arrays")
        for name, value in list(self.extra.items()):
            if not _IDENTIFIER.match(str(name)):
                raise ModelError(f"extra array name {name!r} is not an identifier")
            arr = np.asarray(value)
            if arr.dtype.kind not in "biuf":
                raise ModelError(f"extra array {name} must hold numbers")
            self.extra[name] = arr
        for label in ("keywords", "traits", "features", "classes", "notes"):
            value = getattr(self, label)
            if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                raise ModelError(f"{label} must be a list of text")
        if not isinstance(self.command, str) or not self.command:
            raise ModelError("command must be text")
        if self.status is not None and not isinstance(self.status, str):
            raise ModelError("status must be text")
        for label in ("sample", "counts", "source"):
            if not isinstance(getattr(self, label), dict):
                raise ModelError(f"{label} must be a mapping")
        for key, value in self.counts.items():
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ModelError(f"count {key!r} must be a whole number of people, not {value!r}")
        _validate_blocks(self.blocks, self.block_weights)
        return self


def _float_array(label: str, value: Any, shape: tuple | None) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "iuf":
        raise ModelError(f"{label} must hold numbers")
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    if shape is not None and arr.shape != shape:
        raise ModelError(f"{label} has shape {arr.shape}, expected {shape}")
    return arr


def _validate_blocks(blocks: Any, weights: np.ndarray) -> None:
    if not isinstance(blocks, dict) or set(blocks) != set(_BLOCK_KEYS):
        raise ModelError(f"blocks must have the keys {', '.join(_BLOCK_KEYS)}")
    B = weights.size
    if blocks["n_blocks"] != B:
        raise ModelError(f"the block definition has {blocks['n_blocks']} blocks; the replicates have {B}")
    if blocks["weights"] not in WEIGHT_RULES:
        raise ModelError(f"block weights must be {' or '.join(WEIGHT_RULES)}")
    sizes = blocks["sizes"]
    if sizes is not None:
        if not isinstance(sizes, list) or len(sizes) != B:
            raise ModelError(f"blocks.sizes must list {B} sizes")
        s = np.asarray(sizes, dtype=np.float64)
        if not np.all(np.isfinite(s)) or np.any(s < 0):
            raise ModelError("block sizes must be finite and not negative")
        if blocks["weights"] == "sizes" and not np.allclose(weights, s / s.sum(), rtol=1e-12, atol=1e-15):
            raise ModelError("block_weights do not follow the block sizes")
    elif blocks["weights"] == "sizes":
        raise ModelError("weights 'sizes' needs blocks.sizes")
    if blocks["weights"] == "equal" and not np.allclose(weights, 1.0 / B, rtol=1e-12, atol=0.0):
        raise ModelError("block_weights are not equal although the definition says equal")
    labels = blocks["labels"]
    if labels is not None and (not isinstance(labels, list) or len(labels) != B or len(set(labels)) != B):
        raise ModelError(f"blocks.labels must list {B} distinct labels")
    if blocks["fingerprint"] != _fingerprint(blocks):
        raise ModelError("the block fingerprint does not match the block definition")


# ------------------------------------------------------------------------------------------------------- files
def write_model(path: str | os.PathLike, model: Model, *, overwrite: bool = False) -> Path:
    """Write ``model`` to ``path`` (OUT.model.npz; a prefix gets the suffix), atomically. An existing file is kept
    unless ``overwrite``. Returns the path written."""
    model.validate()
    path = model_path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; choose another output or allow overwriting")
    arrays = {"estimate": model.estimate, "replicates": model.replicates, "block_weights": model.block_weights}
    schema = SCHEMA if set(model.added) - {"crossblock"} else SCHEMA_CROSSBLOCK_ONLY
    for name, value in model.added.items():
        arrays[("crossblock" if schema == SCHEMA_CROSSBLOCK_ONLY else ADDED_PREFIX + name)] = value
    for name, value in model.extra.items():
        arrays[EXTRA_PREFIX + name] = np.asarray(value)
    header = make_header(KIND, schema, command=model.command, content=SHAREABLE, keywords=list(model.keywords),
                         status=model.status, parameters=list(model.parameters),
                         groups={name: g.to_json() for name, g in model.groups.items()}, traits=list(model.traits),
                         features=list(model.features), classes=list(model.classes), sample=model.sample,
                         counts={k: int(v) for k, v in model.counts.items()}, blocks=model.blocks, source=model.source,
                         notes=list(model.notes),
                         arrays={name: list(np.shape(value)) for name, value in arrays.items()})
    try:
        text = dumps_json(header)
    except ValueError as error:
        raise ModelError(f"the header cannot be written as strict JSON ({error}); remove NaN or infinite values "
                         "from sample, counts and source") from None
    with atomic_path(path, exclusive=not overwrite) as tmp:
        np.savez(tmp, header=np.array(text), **arrays)
    return path


def _header(archive: Any, path: Any) -> dict:
    if "header" not in archive.files:
        raise ModelError(f"{path}: not a SUMMIT model file (no header)")
    raw = archive["header"]
    if raw.shape != () or raw.dtype.kind != "U":
        raise ModelError(f"{path}: the model header must be one string")
    try:
        header = loads_json(str(raw.item()))
    except ValueError as error:
        raise ModelError(f"{path}: the model header is not strict JSON ({error})") from None
    if not isinstance(header, dict):
        raise ModelError(f"{path}: the model header must be a JSON object")
    return header


def is_model(path: str | os.PathLike) -> bool:
    """True for a file whose header says it is a SUMMIT model file (reads the header only)."""
    p = Path(path)
    if not p.is_file() or not zipfile.is_zipfile(p):
        return False
    try:
        with np.load(p, allow_pickle=False) as archive:
            return _header(archive, p).get("summit_file") == KIND
    except Exception:
        return False


def read_model(path: str | os.PathLike) -> Model:
    """Read and check a model file; a file that does not follow the format raises ModelError saying what is wrong."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{path}: no such model file (summit fit writes OUT.model.npz with --write-model)")
    if not zipfile.is_zipfile(p):
        raise ModelError(f"{path}: not a SUMMIT model file (not an .npz archive)")
    with np.load(p, allow_pickle=False) as archive:
        header = _header(archive, path)
        kind = header.get("summit_file")
        if kind != KIND:
            raise ModelError(f"{path}: a SUMMIT {kind or 'unknown'} file, not a model file")
        schema = header.get("schema")
        if schema not in (SCHEMA_CROSSBLOCK_ONLY, SCHEMA) or isinstance(schema, bool):
            if isinstance(schema, int) and schema > SCHEMA:
                raise ModelError(f"{path}: model schema {schema} is newer than this SUMMIT reads ({SCHEMA}); "
                                 "update SUMMIT")
            raise ModelError(f"{path}: unsupported model schema {schema!r}")
        if header.get("content") != SHAREABLE:
            raise ModelError(f"{path}: a model file must hold aggregate statistics only")
        missing = [k for k in _HEADER_KEYS if k not in header]
        if missing:
            raise ModelError(f"{path}: the header lacks {', '.join(missing)}")
        shapes = header["arrays"]
        if not isinstance(shapes, dict):
            raise ModelError(f"{path}: header.arrays must map array names to shapes")
        expected = set(shapes) | {"header"}
        if set(archive.files) != expected:
            extra = sorted(set(archive.files) - expected)
            absent = sorted(expected - set(archive.files))
            raise ModelError(f"{path}: arrays do not match the header"
                             + (f"; not listed: {', '.join(extra)}" if extra else "")
                             + (f"; missing: {', '.join(absent)}" if absent else ""))
        known = ("estimate", "replicates", "block_weights") + (("crossblock",) if schema == 1 else ())
        unknown = sorted(n for n in shapes if n not in known and not n.startswith(EXTRA_PREFIX)
                         and not (schema >= 2 and n.startswith(ADDED_PREFIX)))
        if unknown or not {"estimate", "replicates", "block_weights"} <= set(shapes):
            raise ModelError(f"{path}: header.arrays must list estimate, replicates and block_weights"
                             + (f"; unknown arrays {', '.join(unknown)}" if unknown else ""))
        arrays = {}
        for name, shape in shapes.items():
            value = archive[name]
            if list(value.shape) != shape:
                raise ModelError(f"{path}: {name} has shape {list(value.shape)}, the header says {shape}")
            arrays[name] = value
    try:
        groups = header["groups"]
        if not isinstance(groups, dict):
            raise ModelError("groups must map names to groups")
        model = Model(
            parameters=header["parameters"], estimate=arrays["estimate"], replicates=arrays["replicates"],
            block_weights=arrays["block_weights"], blocks=header["blocks"],
            groups={name: Group.from_json(value, name) for name, value in groups.items()},
            added=({"crossblock": arrays["crossblock"]} if "crossblock" in arrays else {}) if schema == 1 else
            {n[len(ADDED_PREFIX):]: v for n, v in arrays.items() if n.startswith(ADDED_PREFIX)},
            extra={name[len(EXTRA_PREFIX):]: value for name, value in arrays.items() if name.startswith(EXTRA_PREFIX)},
            command=header["command"], keywords=header["keywords"], status=header["status"], traits=header["traits"],
            features=header["features"], classes=header["classes"], sample=header["sample"], counts=header["counts"],
            source=header["source"], notes=header["notes"], header=header, path=str(path))
        for label, value in arrays.items():
            if (label in ("estimate", "replicates", "block_weights", "crossblock") or label.startswith(ADDED_PREFIX)) \
                    and value.dtype != np.float64:
                raise ModelError(f"{label} must be float64, not {value.dtype}")
        return model.validate()
    except ModelError as error:
        message = str(error)
        raise ModelError(message if message.startswith(f"{path}:") else f"{path}: {message}") from None


# ------------------------------------------------------------------------------------------------------- report
_SHOWN_PARAMETERS = 30


def describe(model: Model, *, path: str | None = None, read_as: str | None = None) -> dict:
    """A description of a model for ``summit report``: what made it, its parameters and groups, blocks and checks."""
    header = model.header or {}
    jk = model.jackknife()
    se_jk = jk.se
    se = model.standard_errors()
    problems, checks = [], []
    nonfinite = int(np.sum(~np.isfinite(model.estimate)))
    if nonfinite:
        problems.append(f"{nonfinite} parameter(s) have no finite estimate")
    rep_nonfinite = int(np.sum(~np.all(np.isfinite(model.replicates), axis=1)))
    if rep_nonfinite:
        checks.append(f"{rep_nonfinite} of {model.n_blocks} replicates hold values that are not finite; each "
                      "function leaves out the replicates where it is not finite")
    advice = jk.advice()
    if advice:
        checks.append(advice)
    blocks = dict(model.blocks)
    sizes = blocks.pop("sizes")
    if sizes is not None:
        blocks["sizes_min"], blocks["sizes_max"] = float(min(sizes)), float(max(sizes))
    blocks.pop("labels")
    described = {
        "path": path or model.path,
        "kind": "model",
        "read_as": read_as,
        "header": {k: header.get(k) for k in ("summit_file", "schema", "content", "summit_version", "created")},
        "command": model.command,
        "keywords": list(model.keywords),
        "status": model.status,
        "source": model.source,
        "traits": list(model.traits),
        "features": list(model.features),
        "classes": list(model.classes),
        "sample": model.sample,
        "counts": model.counts,
        "blocks": blocks,
        "n_eff": model.n_eff,
        "crossblock": model.crossblock is not None,
        "added": list(model.added),
        "groups": [{"name": n, "shape": list(g.shape), "axis_names": list(g.axis_names), "role": g.role,
                    "component": g.component} for n, g in model.groups.items()],
        "extra": {n: list(np.shape(v)) for n, v in model.extra.items()},
        "parameters": [{"name": n, "estimate": _num(e), "se": _num(s), "se_jackknife": _num(j)}
                       for n, e, s, j in zip(model.parameters, model.estimate, se, se_jk)],
        "notes": list(model.notes),
        "checks": checks,
        "problems": problems,
    }
    return described


def _num(x: float) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def _fmt(x: float | None) -> str:
    return "nan" if x is None else f"{x:.6g}"


def show(d: dict, out: TextIO) -> int:
    """Print a model description; returns 1 when it lists problems, else 0."""
    h = d["header"]
    read_as = f", read as a model from {d['read_as']}" if d.get("read_as") else ""
    schema = f" (schema {h['schema']})" if h.get("schema") is not None else ""
    print(f"{d['path']}: model{schema}, aggregate statistics only{read_as}", file=out)
    words = " ".join(d["keywords"])
    run = f"summit {d['command']}{' ' + words if words else ''}"
    version = f"summit {h['summit_version']}: " if h.get("summit_version") else ""
    created = f", {h['created']}" if h.get("created") else ""
    print(f"made by {version}{run}{created}", file=out)
    if d.get("status"):
        print(f"status: {d['status']}", file=out)
    src = d.get("source") or {}
    if src.get("made_from"):
        print(f"made from: {src['made_from']}", file=out)
    for label in ("traits", "features", "classes"):
        if d[label]:
            print(f"{label}: {', '.join(d[label])}", file=out)
    sample = d.get("sample") or {}
    if sample:
        shown = {k: v for k, v in sample.items() if not isinstance(v, (list, dict))}
        if shown:
            print("sample: " + ", ".join(f"{k} {v}" for k, v in shown.items()), file=out)
    b = d["blocks"]
    rule = "" if b["rule"] in ("", "unknown") else f" ({b['rule']})"
    weights = ("equal weights" if b["weights"] == "equal" else "weights from block sizes")
    source = f"; {b['weights_source']}" if b.get("weights_source") else ""
    print(f"jackknife: {b['n_blocks']} blocks{rule}, {weights}{source}; effective number of blocks "
          f"{d['n_eff']:.1f}", file=out)
    print("blocks pair with another model's: " + ("when the other model has the fingerprint "
                                                  f"{b['fingerprint'][:16]}" if b.get("fingerprint") else
                                                  "never (the SNP axis of the blocks is not recorded)"), file=out)
    added = d.get("added", ["crossblock"] if d["crossblock"] else [])
    print("between-block covariance: " + ("yes, added to the jackknife" if d["crossblock"] else "none"), file=out)
    others = [ADDED_TERMS.get(n, n) for n in added if n != "crossblock"]
    if others:
        print("also added to the jackknife: " + ", ".join(others) + " covariance", file=out)
    if d["groups"]:
        print("groups (use as NAME[label, ...] in --function):", file=out)
        for g in d["groups"]:
            shape = " x ".join(str(s) for s in g["shape"])
            axes = " x ".join(g["axis_names"]) if g["axis_names"] else ""
            role = (f"  {g['role']}" + (f" ({g['component']})" if g["component"] else "")) if g["role"] else ""
            print(f"  {g['name']:<20} {shape:<12} {axes}{role}", file=out)
    if d["extra"]:
        print("extra arrays: " + ", ".join(f"{n} ({' x '.join(str(s) for s in shape)})"
                                           for n, shape in d["extra"].items()), file=out)
    params = d["parameters"]
    se_label = ("se (jackknife + between-block)" if added == ["crossblock"] else
                "se (jackknife + added)" if added else "se (jackknife)")
    print(f"parameters: {len(params)}", file=out)
    print(f"  {'name':<32} {'estimate':>12} {se_label:>14}", file=out)
    for row in params[:_SHOWN_PARAMETERS]:
        print(f"  {row['name']:<32} {_fmt(row['estimate']):>12} {_fmt(row['se']):>14}", file=out)
    if len(params) > _SHOWN_PARAMETERS:
        print(f"  ... {len(params) - _SHOWN_PARAMETERS} more; --json lists every parameter", file=out)
    for note in d["notes"]:
        print(f"note: {note}", file=out)
    for line in d["checks"]:
        print(f"check: {line}", file=out)
    for line in d["problems"]:
        print(f"problem: {line}", file=out)
    return 1 if d["problems"] else 0
