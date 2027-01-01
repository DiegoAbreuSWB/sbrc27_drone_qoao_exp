"""Paired statistics with the instance as the unit: Wilcoxon signed-rank (two-sided),
Holm step-down correction, percentile bootstrap 95% CI of the mean paired difference and
matched-pairs rank-biserial correlation."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon, rankdata


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    out = np.full(m, np.nan)
    ok = np.isfinite(p)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx], kind='stable')]
    k = len(order)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (k - r) * p[i]))
        out[i] = running
    return out


def bootstrap_ci(d, seed, resamples=10000, level=0.95):
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (resamples, len(d)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def rank_biserial(d, tol=1e-12):
    d = np.asarray(d, dtype=float)
    d = d[np.abs(d) > tol]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    wp = r[d > 0].sum()
    wm = r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def paired_test(a, b, seed, tol=1e-12):
    """Compare paired arrays a (treatment) and b (control): d = a - b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    d = a[keep] - b[keep]
    n = len(d)
    nz = d[np.abs(d) > tol]
    if len(nz) == 0:
        p = 1.0
        stat = 0.0
        method = 'all ties'
    else:
        res = wilcoxon(d, zero_method='wilcox', alternative='two-sided')
        p = float(res.pvalue)
        stat = float(res.statistic)
        method = 'wilcoxon(zero_method=wilcox)'
    lo, hi = bootstrap_ci(d, seed)
    return {'n': int(n), 'mean_a': float(a[keep].mean()) if n else float('nan'),
            'mean_b': float(b[keep].mean()) if n else float('nan'),
            'mean_diff': float(d.mean()) if n else float('nan'), 'median_diff': float(np.median(d)) if n else float('nan'),
            'ci95_low': lo, 'ci95_high': hi, 'wins': int((d > tol).sum()), 'ties': int((np.abs(d) <= tol).sum()),
            'losses': int((d < -tol).sum()), 'rank_biserial': rank_biserial(d, tol), 'statistic': stat,
            'p_value': p, 'test': method}
