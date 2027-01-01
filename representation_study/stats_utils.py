"""Instance-level statistics: bootstrap CIs, paired Wilcoxon, Holm, effect sizes."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

BOOT = 10000
BOOT_SEED = 20261213


def boot_ci(x, stat=np.mean, n_boot=BOOT, seed=BOOT_SEED):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    vals = stat(x[idx], axis=1) if stat in (np.mean, np.median) else np.array([stat(x[r]) for r in idx])
    return float(stat(x)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def rank_biserial(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    from scipy.stats import rankdata
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_test(a, b, alternative='two-sided'):
    """Wilcoxon signed-rank on a - b (instance-level pairs)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    nz = int(np.sum(np.abs(d) > 1e-9))
    if nz == 0:
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method='wilcox', alternative=alternative).pvalue)
    m, lo, hi = boot_ci(d)
    return dict(n=len(d), nonzero=nz, mean_diff=m, diff_ci_low=lo, diff_ci_high=hi,
                wins_a_lower=int(np.sum(d < -1e-9)), wins_b_lower=int(np.sum(d > 1e-9)),
                rank_biserial=rank_biserial(d), p=p)


def one_sample_less(x, threshold):
    x = np.asarray(x, float)
    d = x - threshold
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    return float(wilcoxon(d, zero_method='wilcox', alternative='less').pvalue)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
