"""Pre-registered analysis of the offline C3 evaluation (results/v3/preregistration.json -> C3_offline).

Inputs: results/v3/transpilation_v3_{candidates,selection,stale}.csv (transpilation_study_v3.py).
The analysis follows the pre-registration; where the study code deviated from it, the deviation is
reported and the pre-registered variant is computed here:
  D1  instance split: the study code split instances alphabetically ([0::2]); the pre-registered split
      (instance_split.dev_train / test, seed 20261214, stratified) is used here for every test.
  D2  multi-objective weights: the study fitted them by mean within-pool Spearman(score, TV) on its own
      split; the pre-registered rule is "minimum mean regret on dev/W3". Here: simplex grid (step 0.1),
      objective = mean over DEV instances of the instance-mean regret at W3 (S5), the pick restricted to
      the candidates simulated by the study (normalisation over the full valid pool). The fitted weights
      are then applied to the full pool; picks without a simulated value are simulated with --extra-sims
      (same [SIM-R] function as the study). The study's MO selector is reported descriptively as
      "sel_mo_code".
  D3  pool size: 1/5/5/10 transpiler seeds for presets and 5 for forced layouts / fractional instead of
      20 (compute and memory limit, 16 GB machine). Pool best = best simulated candidate (~11 per pool:
      every single-metric pick, S0, default and 6 random), not the best of the whole pool.
  D4  "both worlds": the fitted noise model (noise_fit.json, T09) is evaluated at W3 (S5) only, on every
      candidate simulated in the unfitted world plus all selector picks (--fitted-world).
Secondary, NOT pre-registered (added after the full results showed that ESP picks fractional-RZZ compilations
almost always): 'sel_esp_cz' = the frozen E2 rule (frozen_selector.json: ESP without fractional gates, frozen
before any C3 result); its own Holm family per window (vs S0, vs preset opt3, vs ESP with fractional gates).
Primary outcome (pre-registered): instance mean of regret = TV(selected) - min TV(simulated pool), TEST
instances, W3, p>0 circuits. Holm family per window: ESP vs S0 (TV), MO vs ESP (regret), duration-aware
(idle) ESP vs ESP (regret), ESP vs preset-opt3-seed0 (TV).
Outputs (results/v3/): c3_selector_summary.csv, c3_tests.csv, c3_spearman.csv, c3_family.csv,
c3_stale_tests.csv, c3_layout_counts.json, c3_mo_prereg_weights.json, c3_summary.json
(+ c3_extra_sims.csv, c3_fitted_world.csv from the simulation modes).
"""
import os

# Qiskit 2.4 Rust passes run multi-threaded (rayon); with >1 thread, tie-breaking in layout selection was observed
# to vary between processes for the same seed_transpiler (logs/rayon_determinism.txt). Single thread = reproducible.
os.environ.setdefault('RAYON_NUM_THREADS', '1')

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

import common as C

V3 = C.OUT / 'v3'
PRE = json.loads((V3 / 'preregistration.json').read_text(encoding='utf-8'))
DEV = set(PRE['instance_split']['dev_train'])
TEST = set(PRE['instance_split']['test'])
EXTRA = V3 / 'c3_extra_sims.csv'
FITTED = V3 / 'c3_fitted_world.csv'
WINDOWS = ['S5', 'S3', 'S1']
SINGLE = {  # same rules as transpilation_study_v3.SELECTORS (copied to avoid importing qiskit for the analysis)
    'sel_esp': ('log_esp', 'max'),
    'sel_idle_esp': ('log_esp_idle', 'max'),
    'sel_min_2q': ('two_qubit', 'min'),
    'sel_min_depth2q': ('depth_2q', 'min'),
    'sel_min_duration': ('duration_us', 'min'),
}
MO_FEATURES = ['two_qubit', 'depth_2q', 'neg_log_esp', 'duration_us']
QCOLS = ['sim_tv_to_ideal', 'sim_p_quality5', 'sim_p_optimal']
KEY = ['pub', 'snapshot', 'candidate']


# ------------------------------------------------------------------------------------------------ data
def load_pool():
    cand = pd.read_csv(V3 / 'transpilation_v3_candidates.csv')
    ok = cand[cand.error.isna() & ~cand.uses_inoperable.fillna(False).astype(bool)].copy()
    ok = ok[ok.depth > 0]
    ok['neg_log_esp'] = -ok['log_esp']
    ok['neg_log_esp_idle'] = -ok['log_esp_idle']
    return cand, ok


def simulated_table(ok):
    """Unfitted-world [SIM-R] values: study phase 1 + study phase 2 (MO picks) + this script's extra sims."""
    parts = [ok[ok.simulated.fillna(False).astype(bool)][KEY + QCOLS]]
    sel = pd.read_csv(V3 / 'transpilation_v3_selection.csv')
    parts.append(sel[sel.sim_tv_to_ideal.notna()][KEY + QCOLS])
    if EXTRA.exists():
        parts.append(reproducible(pd.read_csv(EXTRA), 'extra')[KEY + QCOLS])
    return pd.concat(parts).drop_duplicates(KEY).reset_index(drop=True)


def minmax(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0.0


def is_frac(name):  # same rule as transpilation_study_v3.is_frac_name
    return name.startswith('frac_') or name.startswith('swapnet_frac')


def pick_single(g, col, how):
    gg = g.sort_values([col, 'log_esp'], ascending=[True, False]) if how == 'min' \
        else g.sort_values([col, 'two_qubit'], ascending=[False, True])
    return gg.iloc[0].candidate


def mo_pick(g, w, restrict=None):
    s = sum(wk * minmax(g[f]) for wk, f in zip(w, MO_FEATURES))
    g = g.assign(mo=s)
    if restrict is not None:
        g = g[g.candidate.isin(restrict)]
    return g.sort_values(['mo', 'log_esp'], ascending=[True, False]).iloc[0].candidate


def fit_mo_prereg(ok, simt):
    grid = [x / 10 for x in range(11)]
    sim = simt.set_index(KEY).sim_tv_to_ideal
    pools = {k: g for k, g in ok[(ok.snapshot == 'S5') & ok.instance.isin(DEV)].groupby(['pub', 'snapshot'])}
    simulated = {k: set(simt[(simt.pub == k[0]) & (simt.snapshot == k[1])].candidate) for k in pools}
    best_tv = {k: min(sim.loc[(k[0], k[1], c)] for c in simulated[k]) for k in pools}
    inst = {k: g.instance.iloc[0] for k, g in pools.items()}
    best, best_val, table = None, np.inf, []
    for a in grid:
        for b in grid:
            for c in grid:
                d = round(1 - a - b - c, 10)
                if d < -1e-9:
                    continue
                w = (a, b, c, max(d, 0.0))
                reg = pd.Series({k: sim.loc[(k[0], k[1], mo_pick(g, w, simulated[k]))] - best_tv[k]
                                 for k, g in pools.items()})
                val = float(reg.groupby(pd.Series(inst)).mean().mean())
                table.append(dict(w=w, dev_mean_regret=val))
                if val < best_val - 1e-12:
                    best, best_val = w, val
    return best, best_val, table


def picks(ok, w_prereg):
    sel_code = pd.read_csv(V3 / 'transpilation_v3_selection.csv')
    code_mo = sel_code[sel_code.selector == 'sel_multiobjective'].set_index(['pub', 'snapshot']).candidate
    out = []
    for (pub, snap), g in ok.groupby(['pub', 'snapshot']):
        row = {'S0_executed': 'S0_executed', 'qiskit_default_o3': 'preset_o3_s0'}
        for name, (col, how) in SINGLE.items():
            row[name] = pick_single(g, col, how)
        row['sel_mo_prereg'] = mo_pick(g, w_prereg)
        cz = g[~g.candidate.map(is_frac)]  # frozen E2 rule: ESP without fractional gates (frozen_selector.json)
        row['sel_esp_cz'] = pick_single(cz, *SINGLE['sel_esp'])
        row['sel_mo_code'] = code_mo.get((pub, snap))
        for k, v in row.items():
            if v is not None and v in set(g.candidate):
                out.append(dict(pub=pub, snapshot=snap, selector=k, candidate=v, instance=g.instance.iloc[0],
                                problem=g.problem.iloc[0]))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ simulation modes
def _sim_worker(task):
    """task = (world, pub, snapshot, [candidates]); compiles each candidate with the study's own thunks."""
    import transpilation_study_v3 as T3
    import noise_calibration as NC
    world, pub, snap, names = task
    if 'S' not in T3.STATE or snap not in T3.STATE['S']:
        T3.setup()
    th = T3.candidate_thunks(pub, snap)
    case = T3.circuit_case(pub)
    S = T3.STATE['S'][snap]
    fit = json.loads((V3 / 'noise_fit.json').read_text(encoding='utf-8'))['parameters']
    rows = []
    for name in names:
        isa = th[name][1]()
        frac = T3.is_frac_name(name)
        m = T3.candidate_metrics(isa, snap, frac)
        if world == 'unfitted':
            q = T3.quality(isa, snap, frac, case)
        else:
            r, mm, e, valid, reference, ideal, _ = case
            # distinct cache key per target: noise_calibration caches noise models by (key, active qubits, params)
            p = NC.simulate(isa, S['frac'] if frac else S['target'], S['cal'], params=fit,
                            key=f'{snap}-fit-{"frac" if frac else "cz"}')
            good = valid & (e <= reference * 1.05 + 1e-7)
            opt = valid & (e <= reference + 1e-7)
            q = dict(sim_tv_to_ideal=float(0.5 * np.abs(p - ideal).sum()), sim_p_quality5=float(p[good].sum()),
                     sim_p_optimal=float(p[opt].sum()))
        rows.append(dict(pub=pub, snapshot=snap, candidate=name, world=world, check_two_qubit=m['two_qubit'],
                         check_log_esp=m['log_esp'], **{k: q[k] for k in QCOLS}))
    return rows


def run_sims(tasks, out_csv, workers):
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=KEY)
    have = set(map(tuple, done[KEY].values.tolist()))
    todo = []
    for world, pub, snap, names in tasks:
        names = [n for n in names if (pub, snap, n) not in have]
        if names:
            todo.append((world, int(pub), snap, names))
    print(f'{out_csv.name}: {len(todo)} pools to simulate ({sum(len(t[3]) for t in todo)} circuits)', flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, rows in enumerate(pool.map(_sim_worker, todo), 1):
            pd.DataFrame(rows).to_csv(out_csv, mode='a', header=not out_csv.exists(), index=False)
            print(f'  [{k}/{len(todo)}] pub {rows[0]["pub"]} {rows[0]["snapshot"]}: {len(rows)} circuits', flush=True)


NONREPRO = V3 / 'c3_nonreproducible.csv'


def check_recompiled(ok, sims, label):
    """Guard: recompiled circuits must reproduce the study's metrics. Rows that do not (the level-3 compilation is not
    always bit-for-bit reproducible) are written to c3_nonreproducible.csv and EXCLUDED from the analysis; a large
    fraction aborts."""
    m = sims.merge(ok[KEY + ['two_qubit', 'log_esp']], on=KEY, how='left')
    bad = m[(m.two_qubit != m.check_two_qubit) | (np.abs(m.log_esp - m.check_log_esp) > 1e-9)].assign(source=label)
    if len(bad) > 0.10 * len(m):
        raise SystemExit(f'{len(bad)}/{len(m)} recompiled circuits differ from the study: {bad.head(3).to_dict("records")}')
    old = pd.read_csv(NONREPRO) if NONREPRO.exists() else pd.DataFrame()
    pd.concat([old, bad]).drop_duplicates(KEY + ['source']).to_csv(NONREPRO, index=False)
    return bad


def reproducible(df, label):
    if not NONREPRO.exists():
        return df
    bad = pd.read_csv(NONREPRO)
    bad = set(map(tuple, bad[bad.source == label][KEY].values.tolist()))
    return df[[tuple(x) not in bad for x in df[KEY].values.tolist()]]


# ------------------------------------------------------------------------------------------------ statistics
def wilcoxon(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = d[np.abs(d) > 1e-15]
    if len(nz) == 0:
        return dict(p=1.0, rank_biserial=0.0, median_diff=float(np.median(d)), wins=0, losses=0)
    res = stats.wilcoxon(nz, zero_method='wilcox', alternative='two-sided')
    r = stats.rankdata(np.abs(nz))
    return dict(p=float(res.pvalue), rank_biserial=float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()),
                median_diff=float(np.median(d)), wins=int((d > 0).sum()), losses=int((d < 0).sum()))


def boot(d, reps=2000, seed=7):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(d, size=(reps, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def evaluated(pk, simt):
    """Per-circuit selector values with regret against the best simulated candidate of the pool."""
    sim = simt.copy()
    best = sim.groupby(['pub', 'snapshot']).sim_tv_to_ideal.min().rename('pool_best_tv').reset_index()
    ev = pk.merge(sim, on=KEY, how='left').merge(best, on=['pub', 'snapshot'], how='left')
    ev['regret'] = ev.sim_tv_to_ideal - ev.pool_best_tv
    return ev


def instance_means(ev, selector, col, window, insts):
    d = ev[(ev.selector == selector) & (ev.snapshot == window) & ev.instance.isin(insts)]
    return d.groupby('instance')[col].mean()


FAMILY = [('sel_esp', 'S0_executed', 'sim_tv_to_ideal', 'H_C3a ESP vs S0 (TV)'),
          ('sel_mo_prereg', 'sel_esp', 'regret', 'H_C3b MO vs ESP (regret)'),
          ('sel_idle_esp', 'sel_esp', 'regret', 'H_C3c duration-aware ESP vs ESP (regret)'),
          ('sel_esp', 'qiskit_default_o3', 'sim_tv_to_ideal', 'ESP vs preset opt3 seed 0 (TV)')]


FAMILY_E2 = [('sel_esp_cz', 'S0_executed', 'sim_tv_to_ideal', 'E2 rule (ESP, CZ only) vs S0 (TV)'),
             ('sel_esp_cz', 'qiskit_default_o3', 'sim_tv_to_ideal', 'E2 rule vs preset opt3 seed 0 (TV)'),
             ('sel_esp_cz', 'sel_esp', 'sim_tv_to_ideal', 'E2 rule vs ESP with fractional gates (TV)')]


def tests_for(ev, world, windows, insts, split, family=None, family_name='preregistered'):
    rows = []
    for w in windows:
        fam = []
        for a, b, col, label in (family or FAMILY):
            xa, xb = instance_means(ev, a, col, w, insts), instance_means(ev, b, col, w, insts)
            idx = xa.index.intersection(xb.index)
            if len(idx) < 3:
                continue
            d = (xa.loc[idx] - xb.loc[idx]).to_numpy()
            lo, hi = boot(d)
            fam.append(dict(world=world, window=w, split=split, family=family_name, comparison=label, a=a, b=b, metric=col,
                            n_instances=len(idx), mean_a=float(xa.loc[idx].mean()), mean_b=float(xb.loc[idx].mean()),
                            mean_diff=float(d.mean()), ci_low=lo, ci_high=hi, **wilcoxon(xa.loc[idx], xb.loc[idx])))
        if fam:
            ph = holm([f['p'] for f in fam])
            for f, h in zip(fam, ph):
                f['p_holm'] = float(h)
            rows += fam
    return rows


def selector_summary(ev, world):
    rows = []
    for (sel, w), d in ev.groupby(['selector', 'snapshot']):
        for split, insts in (('test', TEST), ('dev', DEV), ('all', DEV | TEST)):
            dd = d[d.instance.isin(insts)]
            if dd.empty:
                continue
            inst = dd.groupby('instance').agg(tv=('sim_tv_to_ideal', 'mean'), regret=('regret', 'mean'),
                                              q5=('sim_p_quality5', 'mean'))
            rows.append(dict(world=world, selector=sel, window=w, split=split, circuits=len(dd),
                             missing_sim=int(dd.sim_tv_to_ideal.isna().sum()), tv=inst.tv.mean(),
                             regret=inst.regret.mean(), p_quality5=inst.q5.mean(),
                             frac_pool_best=float((dd.regret <= 1e-12).mean()),
                             frac_within_0005=float((dd.regret <= 0.005).mean())))
    return rows


def spearman_table(ok, simt):
    m = ok.merge(simt, on=KEY, how='inner', suffixes=('', '_s'))
    tv = 'sim_tv_to_ideal_s' if 'sim_tv_to_ideal_s' in m else 'sim_tv_to_ideal'
    metrics = ['neg_log_esp', 'neg_log_esp_idle', 'two_qubit', 'depth_2q', 'duration_us']
    per_pool = []
    for (pub, w), g in m.groupby(['pub', 'snapshot']):
        if len(g) < 4 or g[tv].nunique() < 2:
            continue
        row = dict(pub=pub, window=w, instance=g.instance.iloc[0], problem=g.problem.iloc[0], n=len(g))
        for k in metrics:
            row[k] = float(stats.spearmanr(g[k], g[tv]).statistic) if g[k].nunique() > 1 else np.nan
        per_pool.append(row)
    pp = pd.DataFrame(per_pool)
    out = []
    for w, g in pp.groupby('window'):
        for split, insts in (('test', TEST), ('all', DEV | TEST)):
            gg = g[g.instance.isin(insts)]
            inst = gg.groupby('instance')[metrics].mean()
            row = dict(window=w, split=split, pools=len(gg), **{f'rho_{k}': float(inst[k].mean()) for k in metrics})
            ok_idx = inst[['neg_log_esp', 'two_qubit']].dropna().index
            t = wilcoxon(inst.loc[ok_idx, 'neg_log_esp'], inst.loc[ok_idx, 'two_qubit'])
            row.update(H_C3e_diff=float((inst.loc[ok_idx, 'neg_log_esp'] - inst.loc[ok_idx, 'two_qubit']).mean()),
                       H_C3e_p=t['p'], H_C3e_wins=t['wins'], H_C3e_losses=t['losses'])
            out.append(row)
    return pp, pd.DataFrame(out)


def family_table(ok, simt, pk):
    m = ok.merge(simt, on=KEY, how='inner', suffixes=('', '_s'))
    tv = 'sim_tv_to_ideal_s' if 'sim_tv_to_ideal_s' in m else 'sim_tv_to_ideal'
    best = m.loc[m.groupby(['pub', 'snapshot'])[tv].idxmin()][['pub', 'snapshot', 'problem', 'family', 'candidate']]
    best['who'] = 'pool_best_simulated'
    esp = pk[pk.selector == 'sel_esp'].merge(ok[KEY + ['family']], on=KEY)[['pub', 'snapshot', 'problem', 'family',
                                                                          'candidate']]
    esp['who'] = 'sel_esp'
    allf = pd.concat([best, esp])
    allf['routed'] = ~allf.family.str.startswith('swapnet')
    tab = allf.groupby(['who', 'snapshot', 'problem', 'family']).size().rename('count').reset_index()
    routed = allf.groupby(['who', 'snapshot', 'problem']).routed.mean().rename('frac_routed').reset_index()
    return tab, routed


def stale_tests():
    p = V3 / 'transpilation_v3_stale.csv'
    if not p.exists():
        return pd.DataFrame()
    st = pd.read_csv(p)
    plan_inst = pd.read_csv(V3 / 'transpilation_v3_selection.csv')[['pub', 'instance']].drop_duplicates()
    st = st.merge(plan_inst, on='pub', how='left')
    rows = []
    for src, g in st.groupby('chosen_on'):
        for split, insts in (('all', DEV | TEST), ('test', TEST)):
            gg = g[g.instance.isin(insts)]
            for col in ('sim_tv_to_ideal', 'sim_p_quality5'):
                inst = gg.groupby('instance').apply(lambda x: (x[col] - x[f'fresh_{col}']).mean(), include_groups=False)
                lo, hi = boot(inst.to_numpy())
                t = wilcoxon(inst.to_numpy(), np.zeros(len(inst)))
                rows.append(dict(chosen_on=src, evaluated_on='S5', split=split, metric=col, n_instances=len(inst),
                                 circuits=len(gg), mean_stale_minus_fresh=float(inst.mean()), ci_low=lo, ci_high=hi,
                                 same_candidate_name=float((gg.candidate == gg.fresh_candidate).mean()), **t))
    return pd.DataFrame(rows)


def layout_counts(ok, pk):
    out = {}
    for sel in ('sel_esp', 'sel_esp_cz', 'S0_executed', 'qiskit_default_o3', 'sel_idle_esp'):
        d = pk[(pk.selector == sel) & (pk.snapshot == 'S5')].merge(ok[KEY + ['physical']], on=KEY)
        for prob, g in d.groupby('problem'):
            cnt = {}
            for s in g.physical:
                for q in str(s).split():
                    cnt[int(q)] = cnt.get(int(q), 0) + 1
            out.setdefault(sel, {})[prob] = dict(circuits=len(g), qubit_counts={str(k): v for k, v in sorted(cnt.items())})
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extra-sims', action='store_true', help='simulate (unfitted world) selector picks missing a value')
    ap.add_argument('--fitted-world', action='store_true', help='simulate W3 (S5) pools under the fitted noise model')
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    cand, ok = load_pool()
    simt = simulated_table(ok)
    w_pre, dev_regret, grid = fit_mo_prereg(ok, simt)
    json.dump(dict(weights=dict(zip(MO_FEATURES, w_pre)), dev_mean_regret=dev_regret, objective=
                   'mean over DEV instances of instance-mean regret at S5, pick among study-simulated candidates',
                   dev=sorted(DEV), test=sorted(TEST), grid=grid), open(V3 / 'c3_mo_prereg_weights.json', 'w'),
              indent=1, default=float)
    pk = picks(ok, w_pre)
    if args.extra_sims:
        have = set(map(tuple, simt[KEY].values.tolist()))
        miss = pk[[tuple(x) not in have for x in pk[KEY].values.tolist()]]
        tasks = [('unfitted', pub, snap, sorted(set(g.candidate))) for (pub, snap), g in miss.groupby(['pub', 'snapshot'])]
        run_sims(tasks, EXTRA, args.workers)
        if EXTRA.exists():
            check_recompiled(ok, pd.read_csv(EXTRA), 'extra')
        simt = simulated_table(ok)
    if args.fitted_world:
        s5 = simt[simt.snapshot == 'S5']
        need = pd.concat([s5[KEY], pk[pk.snapshot == 'S5'][KEY]]).drop_duplicates()
        tasks = [('fitted', pub, 'S5', sorted(set(g.candidate))) for pub, g in need.groupby('pub')]
        run_sims(tasks, FITTED, args.workers)
        check_recompiled(ok, pd.read_csv(FITTED), 'fitted')

    ev = evaluated(pk, simt)
    summ = selector_summary(ev, 'unfitted')
    tests = tests_for(ev, 'unfitted', WINDOWS, TEST, 'test') + tests_for(ev, 'unfitted', WINDOWS, DEV | TEST, 'all')
    tests += tests_for(ev, 'unfitted', WINDOWS, TEST, 'test', FAMILY_E2, 'E2 rule (secondary)')
    tests += tests_for(ev, 'unfitted', WINDOWS, DEV | TEST, 'all', FAMILY_E2, 'E2 rule (secondary)')
    if FITTED.exists():
        fw = reproducible(pd.read_csv(FITTED), 'fitted')[KEY + QCOLS]
        evf = evaluated(pk[pk.snapshot == 'S5'], fw)
        summ += selector_summary(evf, 'fitted')
        tests += tests_for(evf, 'fitted', ['S5'], TEST, 'test') + tests_for(evf, 'fitted', ['S5'], DEV | TEST, 'all')
        tests += tests_for(evf, 'fitted', ['S5'], TEST, 'test', FAMILY_E2, 'E2 rule (secondary)')
        tests += tests_for(evf, 'fitted', ['S5'], DEV | TEST, 'all', FAMILY_E2, 'E2 rule (secondary)')
    summ, tests = pd.DataFrame(summ), pd.DataFrame(tests)
    summ.to_csv(V3 / 'c3_selector_summary.csv', index=False)
    tests.to_csv(V3 / 'c3_tests.csv', index=False)
    pp, sp = spearman_table(ok, simt)
    pp.to_csv(V3 / 'c3_spearman_per_pool.csv', index=False)
    sp.to_csv(V3 / 'c3_spearman.csv', index=False)
    fam, routed = family_table(ok, simt, pk)
    fam.to_csv(V3 / 'c3_family.csv', index=False)
    routed.to_csv(V3 / 'c3_family_routed.csv', index=False)
    stl = stale_tests()
    stl.to_csv(V3 / 'c3_stale_tests.csv', index=False)
    json.dump(layout_counts(ok, pk), open(V3 / 'c3_layout_counts.json', 'w'), indent=1)
    ev.to_csv(V3 / 'c3_evaluated_picks.csv', index=False)
    src = {f: hashlib.sha256((C.HERE / f).read_bytes()).hexdigest() for f in ['analyze_c3.py', 'transpilation_study_v3.py']}
    json.dump(dict(created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), source_sha256=src,
                   deviations=['D1 prereg split used', 'D2 MO weights refit by min regret (study-simulated picks)',
                               'D3 reduced seeds; pool best = best simulated', 'D4 fitted world at S5 only'],
                   missing_sim_values=int(ev.sim_tv_to_ideal.isna().sum()), fitted_world=FITTED.exists(),
                   nonreproducible=(pd.read_csv(NONREPRO).groupby('source').size().to_dict() if NONREPRO.exists() else {}),
                   mo_prereg_weights=dict(zip(MO_FEATURES, w_pre))), open(V3 / 'c3_summary.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(summ[(summ.split == 'test')].round(4).to_string(index=False))
    print(tests[tests.split == 'test'][['world', 'window', 'family', 'comparison', 'n_instances', 'mean_a', 'mean_b', 'mean_diff',
                                        'ci_low', 'ci_high', 'wins', 'losses', 'p', 'p_holm']].round(4).to_string(index=False))
    print(sp.round(3).to_string(index=False))
    print(routed.round(3).to_string(index=False))
    if len(stl):
        print(stl.round(4).to_string(index=False))
    print('missing simulated values among picks:', int(ev.sim_tv_to_ideal.isna().sum()))


if __name__ == '__main__':
    main()
