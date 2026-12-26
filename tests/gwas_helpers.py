"""Synthetic PLINK data and float64 oracles for the association engine (no real data)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import linalg, stats


def write_bed(prefix: Path, X: np.ndarray, chrom=None, pos=None, ids=None, alleles=("A", "G")) -> None:
    """X: people x variants counts of the column-5 allele (A1), NaN for missing calls."""
    n, m = X.shape
    code = np.full(X.shape, 1, np.uint8)  # missing
    obs = np.isfinite(X)
    code[obs & (X == 2)] = 0
    code[obs & (X == 1)] = 2
    code[obs & (X == 0)] = 3
    bpv = (n + 3) // 4
    padded = np.zeros((m, bpv * 4), np.uint8)
    padded[:, :n] = code.T
    packed = (padded[:, 0::4] | (padded[:, 1::4] << 2) | (padded[:, 2::4] << 4) | (padded[:, 3::4] << 6)).astype(np.uint8)
    prefix.with_suffix(".bed").write_bytes(bytes([0x6C, 0x1B, 0x01]) + packed.tobytes())
    chrom = np.ones(m, int) if chrom is None else chrom
    pos = np.arange(1, m + 1) * 100 if pos is None else pos
    with open(prefix.with_suffix(".bim"), "w") as fh:
        for j in range(m):
            fh.write(f"{chrom[j]}\tv{j}\t0\t{pos[j]}\t{alleles[0]}\t{alleles[1]}\n")
    ids = [f"p{i}" for i in range(n)] if ids is None else ids
    with open(prefix.with_suffix(".fam"), "w") as fh:
        for i in range(n):
            fh.write(f"f{ids[i]} {ids[i]} 0 0 1 -9\n")


def synthetic(tmp: Path, *, n=700, m=240, seed=5, missing_rate=0.02):
    rng = np.random.default_rng(seed)
    maf = np.r_[rng.uniform(0.002, 0.02, m // 4), rng.uniform(0.02, 0.5, m - m // 4 - 3), [0.0, 0.5, 0.3]]
    rng.shuffle(maf)
    a1freq = np.where(rng.random(m) < 0.5, maf, 1 - maf)
    X = rng.binomial(2, a1freq, size=(n, m)).astype(float)
    miss = rng.random((n, m)) < rng.uniform(0, missing_rate, m)
    miss[:, :5] = False
    X[miss] = np.nan
    X[:, -1] = np.where(np.isfinite(X[:, -1]), 1.0, np.nan)   # a constant (all heterozygous) variant
    age = rng.normal(55, 8, n)
    sex = (rng.random(n) < 0.5).astype(float)
    pc1, pc2 = rng.normal(size=n), rng.normal(size=n)
    covar = np.column_stack([age, sex, pc1, pc2])
    g = np.nan_to_num(X[:, :20] - np.nanmean(X[:, :20], 0)) @ rng.normal(0, 0.15, 20)
    q1 = 0.02 * age + 0.3 * sex + g + rng.normal(size=n)
    q2 = q1 + rng.normal(size=n)
    q2[rng.random(n) < 0.2] = np.nan
    q3 = 0.5 * pc1 + g + rng.normal(size=n)
    q3[sex == 1] = np.nan                              # sex is constant among this trait's people
    def binary(prev, scale=1.0):
        liab = scale * g + 0.4 * sex + 0.02 * (age - 55) + rng.logistic(size=n)
        return (liab > np.quantile(liab, 1 - prev)).astype(float)
    b1 = binary(0.10)
    b1[rng.random(n) < 0.1] = np.nan
    b2 = binary(0.30)
    b3 = binary(0.04)
    Y = np.column_stack([q1, q2, q3, b1, b2, b3])
    names = ["q1", "q2", "q3", "b1", "b2", "b3"]
    ids = [f"p{i}" for i in range(n)]
    prefix = tmp / "geno"
    write_bed(prefix, X, ids=ids)
    keep_rows = np.arange(n)[rng.random(n) > 0.03]      # a few people have no phenotype row
    with open(tmp / "pheno.tsv", "w") as fh:
        fh.write("FID IID " + " ".join(names) + "\n")
        for i in keep_rows:
            vals = " ".join("NA" if not np.isfinite(v) else f"{v:.10g}" for v in Y[i])
            fh.write(f"f{ids[i]} {ids[i]} {vals}\n")
    with open(tmp / "covar.tsv", "w") as fh:
        fh.write("FID IID age sex pc1 pc2\n")
        for i in range(n):
            if i == 3:
                fh.write(f"f{ids[i]} {ids[i]} NA 1 0 0\n")  # one person lacks a covariate
                continue
            fh.write(f"f{ids[i]} {ids[i]} " + " ".join(f"{v:.10g}" for v in covar[i]) + "\n")
    return {"prefix": prefix, "X": X, "Y": Y, "names": names, "covar": covar, "keep_rows": keep_rows}


def analysis_people(data):
    n = data["X"].shape[0]
    has_pheno = np.zeros(n, bool)
    has_pheno[data["keep_rows"]] = True
    covar_ok = np.ones(n, bool)
    covar_ok[3] = False
    Y = np.where(has_pheno[:, None], data["Y"], np.nan)
    use = covar_ok & np.isfinite(Y).any(1)
    return use, Y


def oracle_linear(data):
    """beta (for A1), se, n per trait x variant: OLS dropping missing calls, covariates collinear within the trait's
    people left out (rank from the trait's people)."""
    X, covar = data["X"], data["covar"]
    use, Y = analysis_people(data)
    P, m = Y.shape[1], X.shape[1]
    beta = np.full((P, m), np.nan)
    se = np.full((P, m), np.nan)
    nn = np.zeros((P, m), int)
    for t in range(P):
        s = use & np.isfinite(Y[:, t])
        Z = np.column_stack([np.ones(s.sum()), covar[s]])
        Zs = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
        Zs[:, 0] = 1.0
        q, r_, piv = linalg.qr(Zs, mode="economic", pivoting=True)
        rank = int((np.abs(np.diag(r_)) > max(Zs.shape) * np.finfo(float).eps * abs(r_[0, 0])).sum())
        for j in range(m):
            x = X[s, j]
            ok = np.isfinite(x)
            Zo = Zs[ok]
            Qo, _ = np.linalg.qr(Zo[:, np.sort(piv[:rank])])
            xo, yo = x[ok], Y[s, t][ok]
            xr = xo - Qo @ (Qo.T @ xo)
            yr = yo - Qo @ (Qo.T @ yo)
            xpx = xr @ xr
            centered = ((xo - xo.mean()) ** 2).sum()
            nn[t, j] = ok.sum()
            if centered <= 1e-8 or xpx <= 1e-9 * max((xo * xo).sum(), 1) or centered / xpx > 50:
                continue
            b = (xr @ yr) / xpx
            rss = yr @ yr - b * (xr @ yr)
            beta[t, j] = b
            se[t, j] = np.sqrt(rss / (ok.sum() - rank - 1) / xpx)
    return beta, se, nn


def oracle_logistic(data, traits=(3, 4, 5)):
    """Score test per binary trait x variant, minor-allele coding, missing calls at the analysed people's mean."""
    X, covar = data["X"], data["covar"]
    use, Y = analysis_people(data)
    m = X.shape[1]
    Xu = X[use]
    mean_a1 = np.nanmean(Xu, 0)
    flip = mean_a1 > 1.0
    Xm = np.where(flip, 2.0 - X, X)
    mean_m = np.where(flip, 2.0 - mean_a1, mean_a1)
    Xm = np.where(np.isfinite(Xm), Xm, mean_m)
    out = {}
    for t in traits:
        s = use & np.isfinite(Y[:, t])
        Z = np.column_stack([np.ones(s.sum()), covar[s]])
        Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
        Z[:, 0] = 1
        y = Y[s, t]
        beta = np.zeros(Z.shape[1])
        for _ in range(100):
            mu = 1 / (1 + np.exp(-Z @ beta))
            step = np.linalg.solve((Z * (mu * (1 - mu))[:, None]).T @ Z, Z.T @ (y - mu))
            beta += step
            if np.abs(step).max() < 1e-12:
                break
        mu = 1 / (1 + np.exp(-Z @ beta))
        w = mu * (1 - mu)
        x = Xm[s]
        proj = Z @ np.linalg.solve((Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ x)
        gt = x - proj
        U = gt.T @ (y - mu)
        I = (gt * gt * w[:, None]).sum(0)
        sign = np.where(flip, -1.0, 1.0)
        xo = np.where(flip, 2 - X[s], X[s])
        nobs = np.isfinite(xo).sum(0)
        cnt = np.nansum(xo, 0)
        mac = np.minimum(cnt, 2 * nobs - cnt)
        centered = np.nansum(xo * xo, 0) - cnt ** 2 / np.maximum(nobs, 1)
        xw = w @ x
        Vw = (x * x * w[:, None]).sum(0) - xw ** 2 / w.sum()
        valid = (mac >= 5) & (centered > 1e-8) & (I > 0) & (Vw <= 50 * I)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = U / np.sqrt(I) * sign
        out[t] = {"U": U * sign, "I": I, "z": z, "gt": gt, "mu": mu, "y": y,
                  "valid": valid, "flip": flip}
    return out


def spa_two_sided(gt, mu, U, I):
    """Exact saddlepoint two-sided P value for the score U = sum g (y - mu)."""
    eta = np.log(mu / (1 - mu))
    m1 = float(mu @ gt)

    def K(t):
        a = eta + t * gt
        return float(np.sum(np.logaddexp(0, a) - np.logaddexp(0, eta)))

    def K1(t):
        return float(gt @ (1 / (1 + np.exp(-(eta + t * gt)))))

    def K2(t):
        p = 1 / (1 + np.exp(-(eta + t * gt)))
        return float((gt * gt) @ (p * (1 - p)))

    def tail(q, upper):
        from scipy.optimize import brentq
        lo, hi = -1.0, 1.0
        while K1(lo) > q:
            lo *= 2
        while K1(hi) < q:
            hi *= 2
        t = brentq(lambda s: K1(s) - q, lo, hi, xtol=1e-14, rtol=1e-14)
        w = np.sign(t) * np.sqrt(2 * (t * q - K(t)))
        v = t * np.sqrt(K2(t))
        r = w + np.log(v / w) / w
        return stats.norm.sf(r) if upper else stats.norm.cdf(r)

    a = abs(U)
    return tail(m1 + a, True) + tail(m1 - a, False)


def firth_offset(gt, mu, y):
    """1-D Firth fit of y on gt with offset logit(mu): estimate and penalized likelihood-ratio statistic."""
    eta = np.log(mu / (1 - mu))

    def pen(b):
        a = eta + b * gt
        p = 1 / (1 + np.exp(-a))
        I = float((p * (1 - p) * gt * gt).sum())
        return float((y * a - np.logaddexp(0, a)).sum()) + 0.5 * np.log(I)

    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda b: -pen(b), bounds=(-20, 20), method="bounded", options={"xatol": 1e-12})
    return res.x, 2 * (pen(res.x) - pen(0.0))


def firth_logistf(X, y, free, beta0, max_iter=200):
    """Penalized log-likelihood maximized over the columns in ``free`` (logistf's algorithm): returns beta, pl."""
    beta = np.array(beta0, float)

    def evaluate(b):
        a = X @ b
        p = 1 / (1 + np.exp(-a))
        w = p * (1 - p)
        A = (X * w[:, None]).T @ X
        sign, logdet = np.linalg.slogdet(A)
        return float((y * a - np.logaddexp(0, a)).sum() + 0.5 * logdet), p, w, A

    pl, p, w, A = evaluate(beta)
    for _ in range(max_iter):
        Ainv = np.linalg.inv(A)
        h = w * np.einsum("ij,jk,ik->i", X, Ainv, X)
        u = X.T @ (y - p + h * (0.5 - p))
        delta = np.zeros_like(beta)
        delta[free] = np.linalg.solve(A[np.ix_(free, free)], u[free])
        if np.abs(delta).max() > 5:
            delta *= 5 / np.abs(delta).max()
        if np.abs(delta).max() < 1e-12 * max(1.0, np.abs(beta).max()):
            break
        for _ in range(40):
            nb = beta + delta
            npl, np_, nw, nA = evaluate(nb)
            if npl >= pl - 1e-12 * abs(pl):
                break
            delta *= 0.5
        beta, pl, p, w, A = nb, npl, np_, nw, nA
    return beta, pl


def firth_exact(Zt, x, y, null_coef):
    """Firth fit of y on [Zt | x] and the penalized likelihood-ratio statistic for the x effect."""
    X = np.column_stack([Zt, x])
    r = X.shape[1]
    b0 = np.r_[null_coef, 0.0]
    _, pl0 = firth_logistf(X, y, np.arange(r - 1), b0)
    b1, pl1 = firth_logistf(X, y, np.arange(r), b0)
    return b1[-1], 2 * (pl1 - pl0)


def families(tmp: Path, *, sibships=150, alone=150, m=900, seed=11, missing_rate=0.01, sibs=3, causal=60, chromosomes=(1, 2, 3),
             frequency=(0.05, 0.5)):
    """Two parents and `sibs` children per sibship and `alone` unrelated people, with traits of genetic and of shared family
    effects: q1, q2 (missing for a fifth), b (0/1). Writes geno, pheno.tsv, covar.tsv and pairs.txt, whose kinship is that of the
    pedigree. The last `m - causal` variants have no effect."""
    rng = np.random.default_rng(seed)
    size = 2 + sibs
    founders, n = 2 * sibships + alone, sibships * size + alone
    freq = rng.uniform(*frequency, m)
    hap = (rng.random((founders, 2, m)) < freq)
    X, family, pairs = np.empty((n, m)), np.r_[np.repeat(np.arange(sibships), size), sibships + np.arange(alone)], []
    pick = lambda parent: np.where(rng.random(m) < 0.5, hap[parent, 0], hap[parent, 1]).astype(float)
    for f in range(sibships):
        at = f * size
        X[at], X[at + 1] = hap[2 * f].sum(0), hap[2 * f + 1].sum(0)
        for k in range(sibs):
            X[at + 2 + k] = pick(2 * f) + pick(2 * f + 1)
            pairs += [(at, at + 2 + k), (at + 1, at + 2 + k)] + [(at + 2 + j, at + 2 + k) for j in range(k)]
    X[sibships * size:] = hap[2 * sibships:].sum(1)
    pairs = np.array(pairs)
    std = (X[:, :causal] - 2 * freq[:causal]) / np.sqrt(2 * freq[:causal] * (1 - freq[:causal]))
    g = std @ rng.normal(0, np.sqrt(0.5 / causal), causal)
    shared = rng.normal(0, np.sqrt(0.3), family.max() + 1)[family]
    covar = np.column_stack([rng.normal(55, 8, n), rng.random(n) < 0.5]).astype(float)
    q1 = g + shared + 0.02 * covar[:, 0] + rng.normal(0, np.sqrt(0.3), n)
    q2 = 0.5 * g + shared + rng.normal(0, 0.7, n)
    q2[rng.random(n) < 0.2] = np.nan
    b = (g + 1.5 * shared + rng.normal(0, 0.6, n) > 0.9).astype(float)
    Y, order = np.column_stack([q1, q2, b]), rng.permutation(n)            # relatives are not neighbours in the files
    X, Y, covar, family = X[order], Y[order], covar[order], family[order]
    first, second = np.argsort(order)[pairs].T
    called = X.copy()
    called[rng.random(X.shape) < missing_rate] = np.nan
    ids = [f"p{i}" for i in range(n)]
    write_bed(tmp / "geno", called, ids=ids, chrom=np.sort(np.resize(chromosomes, m)))
    for name, table, names in (("pheno", Y, ["q1", "q2", "b"]), ("covar", covar, ["age", "sex"])):
        with open(tmp / f"{name}.tsv", "w") as fh:
            fh.write("FID IID " + " ".join(names) + "\n")
            for who, row in zip(ids, table):
                fh.write(f"f{who} {who} " + " ".join("NA" if not np.isfinite(v) else f"{v:.10g}" for v in row) + "\n")
    with open(tmp / "pairs.txt", "w") as fh:
        fh.write("#FID1 IID1 FID2 IID2 NSNP HETHET IBS0 KINSHIP\n")
        fh.writelines(f"f{ids[a]} {ids[a]} f{ids[b]} {ids[b]} 1 0 0 0.25\n" for a, b in zip(first, second))
    S = np.zeros((n, n))
    S[first, second] = S[second, first] = 0.5
    return {"tmp": tmp, "prefix": tmp / "geno", "X": called, "Y": Y, "names": ["q1", "q2", "b"], "covar": covar, "S": S,
            "family": family, "causal": causal, "keep_rows": np.arange(n)}
