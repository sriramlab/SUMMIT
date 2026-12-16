"""Analysis scales: monotone maps of a measured trait on which a source model's genetic shifts are additive."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

KINDS = ("raw", "log", "log1p", "boxcox", "irnt")


class Scale:
    """A monotone map of the measured trait.

    kind: ``raw`` | ``log`` | ``log1p`` | ``boxcox`` (power ``lam`` applied to the measured value, (x^lam - 1) / lam, or log x
    when lam = 0) | ``irnt`` (rank-normal over a reference sample of measured values: Phi^-1((rank - 0.5) / n) with average
    ranks; between distinct values the map is linear in the rank position, and values beyond the range clamp at the ends).
    ``to`` maps measured values to the scale and ``frm`` back."""

    def __init__(self, kind, lam=None, ref=None):
        if kind not in KINDS:
            raise ValueError(f"unknown scale {kind!r}; one of {', '.join(KINDS)}")
        self.kind = kind
        self.lam = None if lam is None else float(lam)
        if kind == "irnt":
            if ref is None:
                raise ValueError("the irnt scale needs a reference sample")
            v = np.sort(np.asarray(ref, dtype=float))
            if not np.isfinite(v).all():
                raise ValueError("the irnt reference sample must be finite")
            n = len(v)
            self.xs, idx, cnt = np.unique(v, return_index=True, return_counts=True)
            self.us = (idx + cnt / 2.0) / n
        elif kind == "boxcox" and lam is None:
            raise ValueError("the boxcox scale needs its power (boxcox:LAM)")

    @classmethod
    def parse(cls, spec, ref=None):
        """``raw``, ``log``, ``log1p``, ``irnt`` or ``boxcox:LAM``."""
        spec = str(spec).strip()
        if spec.startswith("boxcox:"):
            return cls("boxcox", lam=float(spec.split(":", 1)[1]))
        return cls(spec, ref=ref)

    @property
    def label(self):
        return f"boxcox:{self.lam:.17g}" if self.kind == "boxcox" else self.kind

    def to(self, x):
        x = np.asarray(x, dtype=float)
        if self.kind == "raw":
            return x
        if self.kind == "log":
            return np.log(x)
        if self.kind == "log1p":
            return np.log1p(x)
        if self.kind == "irnt":
            return norm.ppf(np.interp(x, self.xs, self.us))
        return np.log(x) if abs(self.lam) < 1e-8 else (np.power(x, self.lam) - 1.0) / self.lam

    def frm(self, a):
        a = np.asarray(a, dtype=float)
        if self.kind == "raw":
            return a
        if self.kind == "log":
            return np.exp(a)
        if self.kind == "log1p":
            return np.expm1(a)
        if self.kind == "irnt":
            return np.interp(norm.cdf(a), self.us, self.xs)
        if abs(self.lam) < 1e-8:
            return np.exp(a)
        return np.power(np.maximum(self.lam * a + 1.0, 1e-300), 1.0 / self.lam)

    def valid(self, x):
        """Measured values the scale is defined at."""
        x = np.asarray(x, dtype=float)
        if self.kind in ("log", "boxcox"):
            return np.isfinite(x) & (x > 0)
        if self.kind == "log1p":
            return np.isfinite(x) & (x > -1)
        return np.isfinite(x)
