"""Saddlepoint P values of the logistic score test for many pairs of a variant and a trait at a time, on a GPU or with
NumPy. The method is that of `spa_batch` in src/native/gwascore.cpp, which serves runs on the CPU.

For a pair, the score is Q = sum_i g_i y_i over the trait's people, with g the genotype after the covariates in the null
model's weights, and under the null

    K(t) = sum_i [softplus(eta_i + t g_i) - softplus(eta_i)],     eta = logit(mean of y).

P(Q >= q) follows from the root of K'(t) = q (Barndorff-Nielsen). The sums over people are the whole cost. A kernel forms
them for every tail of a batch at once, and the search for the roots runs on the host.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import stats

from ..core.products import ProductError

OUTSIDE = -800.0                        # eta of a person without the trait, who then adds exactly 0 to every sum
PIECE = 2048                            # people whose terms 32 threads add up
MOST = 4096                             # pairs per batch

SOURCE = r"""
typedef long long i64;
__device__ __forceinline__ double warp_sum(double v) {
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// For every tail j: K', K'', K''' at t[j] and, where `value` asks for it, the sum of softplus(eta + t g), in parts of
// PIECE people. With e = exp(-|a|) and p the logistic function of a = eta + t g: p (1 - p) = e / (1 + e)^2 and
// softplus(a) = max(a, 0) + log1p(e).
extern "C" __global__ void cumulant_sums(const double* eta, const double* g, int n, int pieces, const int* pair,
                                         const int* trait, const double* t, const int* value, double* out) {
    int j = blockIdx.y, piece = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (piece >= pieces) return;
    const double *h = eta + (i64)trait[j] * n, *x = g + (i64)pair[j] * n;
    double at = t[j], k0 = 0, k1 = 0, k2 = 0, k3 = 0;
    int stop = min((piece + 1) * PIECE, n);
    for (int i = piece * PIECE + lane; i < stop; i += 32) {
        double gi = x[i], a = h[i] + at * gi, e = exp(-fabs(a)), inv = 1.0 / (1.0 + e);
        double w = gi * gi * e * inv * inv, d = (1.0 - e) * inv;
        k1 += gi * (a >= 0 ? inv : e * inv);
        k2 += w;
        k3 += gi * w * (a >= 0 ? -d : d);
        if (value[j]) k0 += (a > 0 ? a : 0.0) + log1p(e);
    }
    k0 = warp_sum(k0); k1 = warp_sum(k1); k2 = warp_sum(k2); k3 = warp_sum(k3);
    if (lane == 0) { double* o = out + 4 * ((i64)j * pieces + piece); o[0] = k0; o[1] = k1; o[2] = k2; o[3] = k3; }
}
"""


@lru_cache(maxsize=None)
def _kernel():
    import cupy
    return cupy.RawModule(code=SOURCE, options=("-std=c++14", f"-DPIECE={PIECE}")).get_function("cumulant_sums")


def tail_areas(sums, q, mean, var, third, upper) -> np.ndarray:
    """P(Q >= q), or P(Q <= q) where `upper` is False, of variables with these means, variances and third cumulants; NaN
    where the search for the root fails. sums(which, t, value) returns K, K', K'' and K''' of the variables `which` at t;
    K may be left out where `value` is False."""
    spread = np.sqrt(var)
    with np.errstate(all="ignore"):
        root = np.sqrt(var * var + 2.0 * third * (q - mean))             # start: K' to second order
        t = np.where(np.isfinite(root) & (root > 0), 2.0 * (q - mean) / (var + root), (q - mean) / var)
        low, high = np.full(t.size, -np.inf), np.full(t.size, np.inf)
        last = np.full(t.size, np.inf)                                    # the step that led to t
        k0, k2 = np.full(t.size, np.nan), np.full(t.size, np.nan)
        which = np.arange(t.size)
        for number in range(100):
            at = t[which]
            value = (np.abs(last[which]) < 1e-2 * np.abs(at)) | (number >= 3)
            f0, f1, f2, f3 = sums(which, at, value)
            h = f1 - q[which]
            high[which] = np.where(h > 0, np.minimum(high[which], at), high[which])
            low[which] = np.where(h > 0, low[which], np.maximum(low[which], at))
            newton = -h / f2
            halley = -2.0 * h * f2 / (2.0 * f2 * f2 - h * f3)
            step = np.where((2.0 * f2 * f2 > h * f3) & (np.abs(halley) <= 2.0 * np.abs(newton)), halley, newton)
            step = np.where((f2 > 0) & np.isfinite(step), step, 0.0)
            close = (np.abs(h) <= 1e-10 * spread[which]) | (np.abs(step) <= 1e-7 * np.abs(at))
            done = close & value                                          # carry K and K'' over the last, tiny step
            some = which[done]
            k0[some] = (f0 + step * (f1 + step * (f2 / 2.0 + step * f3 / 6.0)))[done]
            k2[some] = (f2 + step * f3)[done]
            t[some] += step[done]
            onward = at + step
            within = (onward > low[which]) & (onward < high[which]) & (step != 0)
            halved = 0.5 * (low[which] + high[which])
            beyond = at - np.sign(h) * np.maximum(1.0, np.abs(at))
            onward = np.where(close, at, np.where(within, onward, np.where(np.isfinite(halved), halved, beyond)))
            last[which] = np.where(close, 0.0, onward - at)
            t[which] = np.where(done, t[which], onward)
            which = which[~done]
            if not which.size:
                break
        inner = 2.0 * (t * q - k0)
        w, v = np.copysign(np.sqrt(inner), t), t * np.sqrt(k2)
        normal = (np.abs(w) < 1e-8) | ~(v / w > 0)
        z = np.where(normal, (q - mean) / spread, w + np.log(v / w) / w)
    z[which] = np.nan
    z[~((inner >= 0) & (k2 > 0))] = np.nan
    return stats.norm.sf(np.where(upper, z, -z))


class Saddlepoint:
    """The P values of one family's traits on one device. `products` holds the people, in whose order `eta` (people x
    traits) and `observed` (which people have each trait) are; `design` is the covariate matrix on the device."""

    def __init__(self, products, eta, observed, design) -> None:
        self.p, self.xp, self.design = products, products.xp, design
        self.eta = self.xp.asarray(np.where(observed, eta, OUTSIDE).T.copy())
        self.null = np.where(observed, np.logaddexp(0.0, eta), 0.0).sum(axis=0)
        self.batch = int(np.clip(products.scratch_bytes // (8 * products.n), 1, MOST))

    def p_values(self, block, variants, traits, score, info, coefficients) -> np.ndarray:
        """Two-sided P values of the score statistics `score` with variances `info`, NaN where the search for a root
        fails. A pair is a variant of `block` and a trait; row by row, `coefficients` are those of the variant on the
        covariates in the trait's null model (on the device)."""
        out = np.empty(len(variants))
        for a in range(0, len(variants), self.batch):
            e = slice(a, a + self.batch)
            out[e] = self._batch(block, variants[e], traits[e], np.abs(score[e]), info[e], coefficients[e])
        return out

    def _batch(self, block, variants, traits, score, info, coefficients):
        xp = self.xp
        mean = block.mean[variants]
        g = -(coefficients @ self.design.T)                              # pair x person
        self.p.add_genotypes(block, variants, np.stack([2.0 - mean, np.zeros_like(mean), 1.0 - mean, -mean], axis=1), g)
        everyone = np.arange(len(variants))

        def sums(pairs, t, value):
            f = self._sums(g, pairs, traits[pairs], t, value)
            f[0] -= self.null[traits[pairs]]
            return f
        _, first, second, third = sums(everyone, np.zeros(everyone.size), np.zeros(everyone.size, bool))
        if not np.allclose(second, info, rtol=1e-5, atol=0.0):           # the same variance from the products
            raise ProductError(f"{self.p.device}: the variances of {everyone.size} score statistics disagree")
        upper = np.arange(2 * everyone.size) < everyone.size
        area = tail_areas(lambda which, t, value: sums(which % everyone.size, t, value),
                          np.r_[first + score, first - score], *(np.r_[v, v] for v in (first, info, third)), upper)
        return np.minimum(area[upper] + area[~upper], 1.0)

    def _sums(self, g, pairs, traits, t, value) -> np.ndarray:
        """4 x tails: sums over people of softplus(eta + t g) (0 where `value` is False) and of its first three derivatives in t."""
        xp, n = self.xp, self.p.n
        if xp is np:
            out = np.zeros((4, len(pairs)))
            for j, (pair, trait, at) in enumerate(zip(pairs, traits, t)):
                a = self.eta[trait] + at * g[pair]
                e = np.exp(-np.abs(a))
                mean, w = np.where(a >= 0, 1.0, e) / (1.0 + e), e / np.square(1.0 + e)
                out[:, j] = (np.maximum(a, 0.0) + np.log1p(e)).sum() if value[j] else 0.0, g[pair] @ mean, \
                    np.square(g[pair]) @ w, g[pair] ** 3 @ (w * (1.0 - 2.0 * mean))
            return out
        pieces = -(-n // PIECE)
        parts = xp.empty((len(pairs), pieces, 4))
        _kernel()(((pieces + 3) // 4, len(pairs)), (128, 1),
                  (self.eta, g, np.int32(n), np.int32(pieces), xp.asarray(pairs, dtype=xp.int32),
                   xp.asarray(traits, dtype=xp.int32), xp.asarray(t), xp.asarray(value, dtype=xp.int32), parts))
        return xp.asnumpy(parts.sum(axis=1)).T.copy()
