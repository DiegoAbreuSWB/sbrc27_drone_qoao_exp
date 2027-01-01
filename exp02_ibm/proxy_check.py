"""EXP-02 exploratory (not pre-registered): do the C3 selection proxies rank physical circuits like hardware does?

For each logical circuit (plan index) the arms executed up to 6 distinct physical circuits. Within each logical
circuit we correlate the planning-time proxies (log ESP, estimated duration, 2-qubit gate count) with the hardware
normalized overlap F (raw counts). Within-circuit correlation removes the difficulty of the logical circuit itself.

Usage: python exp02_ibm/proxy_check.py --tag D1 [--exclude-a]
Outputs: exp02_ibm/runs/<tag>/analysis/proxy_vs_hw[_noA].{csv,json}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
PROXIES = {'log_esp': 1, 'duration_us': -1, 'two_qubit': -1, 'depth_2q': -1}  # sign: higher proxy -> better predicted


def main(tag, exclude_a=False):
    run = HERE / 'runs' / tag
    plan = json.loads((run / 'plan.json').read_text(encoding='utf-8'))
    pc = pd.read_csv(run / 'analysis' / 'per_circuit.csv')
    hw = pc[(pc.mitigation == 'raw') & (pc.depth >= 1)][['plan_index', 'unique_index', 'F']].drop_duplicates('unique_index')
    rows = []
    for m in plan['mapping']:
        if m.get('unique_index') is None or not m.get('metrics') or m['arm'] == 'E1_p0':
            continue
        if exclude_a and m['arm'] == 'A_S0':
            continue
        rows.append(dict(plan_index=m['plan_index'], unique_index=m['unique_index'],
                         **{k: m['metrics'].get(k) for k in PROXIES}))
    px = pd.DataFrame(rows).drop_duplicates('unique_index')
    df = px.merge(hw, on=['plan_index', 'unique_index'])
    out, per = {}, []
    for k, sign in PROXIES.items():
        rhos, top_hits, regrets = [], 0, []
        for pi, g in df.groupby('plan_index'):
            if len(g) < 3 or g[k].nunique() < 2:
                continue
            rho = spearmanr(sign * g[k], g.F).statistic
            rhos.append(rho)
            pick = g.loc[(sign * g[k]).idxmax()]
            top_hits += int(pick.F >= g.F.max() - 1e-12)
            regrets.append(g.F.max() - pick.F)
            per.append(dict(proxy=k, plan_index=pi, n=len(g), rho=rho, regret_F=g.F.max() - pick.F))
        rhos = np.array(rhos)
        out[k] = dict(n_logical=len(rhos), median_rho=float(np.median(rhos)), mean_rho=float(np.mean(rhos)),
                      frac_rho_positive=float((rhos > 0).mean()),
                      p_wilcoxon_rho_gt0=float(wilcoxon(rhos, alternative='greater').pvalue),
                      proxy_pick_is_hw_best=top_hits, mean_regret_F=float(np.mean(regrets)))
    pooled = {k: float(spearmanr(s * df[k], df.F).statistic) for k, s in PROXIES.items()}
    suffix = '_noA' if exclude_a else ''
    res = dict(tag=tag, status='exploratory, not pre-registered', excluded_arm_A=exclude_a, distinct_physical_circuits=len(df),
               within_logical=out, pooled_spearman=pooled,
               note='proxies evaluated with the calibration at planning; F from raw hardware counts')
    pd.DataFrame(per).to_csv(run / 'analysis' / f'proxy_vs_hw{suffix}.csv', index=False)
    (run / 'analysis' / f'proxy_vs_hw{suffix}.json').write_bytes(json.dumps(res, indent=1).encode('utf-8'))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='D1')
    ap.add_argument('--exclude-a', action='store_true', help='drop arm A (R1 layout) to test ranking among optimized candidates')
    a = ap.parse_args()
    main(a.tag, a.exclude_a)
