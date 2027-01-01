"""Paired statistics used by TA4: Wilcoxon signed-rank + Holm, bootstrap CIs, effect sizes.

The statistical unit is always supplied by the caller (instance, scenario or trajectory),
never individual shots or individual evaluations.
"""
import numpy as np
from scipy.stats import wilcoxon


def holm(pvalues):
    p = np.asarray([1.0 if v is None or not np.isfinite(v) else float(v) for v in pvalues], float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def bootstrap_ci(values, seed, n_boot=10000, stat=np.mean, alpha=0.05):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (None, None)
    if np.allclose(v, v[0]):
        return (float(v[0]), float(v[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = stat(v[idx], axis=1)
    return (float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2)))


def paired_test(a, b, seed, tol=1e-9):
    """Two-sided paired Wilcoxon on d = a - b (zeros dropped, 'wilcox' convention).

    Returns mean/median difference, bootstrap 95% CI of the mean difference, wins/ties
    (a < b counts as a 'win' for a when lower is better; the caller interprets direction),
    the matched-pairs rank-biserial correlation and the raw p-value.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    d = a - b
    d[np.abs(d) <= tol] = 0.0
    n = len(d)
    lo, hi = bootstrap_ci(d, seed)
    nonzero = d[d != 0]
    out = dict(n=int(n), mean_a=float(a.mean()) if n else None, mean_b=float(b.mean()) if n else None,
               mean_diff=float(d.mean()) if n else None, median_diff=float(np.median(d)) if n else None,
               ci95_low=lo, ci95_high=hi, a_lower=int(np.sum(d < 0)), ties=int(np.sum(d == 0)),
               a_higher=int(np.sum(d > 0)))
    if len(nonzero) == 0:
        out.update(W=None, p_value=1.0, rank_biserial=0.0, note='all paired differences are zero')
        return out
    ranks = _ranks(np.abs(nonzero))
    w_plus = float(ranks[nonzero > 0].sum())
    w_minus = float(ranks[nonzero < 0].sum())
    out['rank_biserial'] = (w_plus - w_minus) / (w_plus + w_minus)
    try:
        res = wilcoxon(nonzero, zero_method='wilcox', alternative='two-sided')
        out.update(W=float(res.statistic), p_value=float(res.pvalue))
    except ValueError as exc:
        out.update(W=None, p_value=1.0, note=str(exc))
    return out


def _ranks(x):
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def add_holm(rows, key='p_value', out='p_holm'):
    adj = holm([r.get(key) for r in rows])
    for r, v in zip(rows, adj):
        r[out] = v
    return rows
