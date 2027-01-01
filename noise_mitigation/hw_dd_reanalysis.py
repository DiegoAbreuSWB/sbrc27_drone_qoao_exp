"""Phase 10 (1): re-analysis of the existing ibm_fez DD + gate-twirling replication data [HW].

Data (frozen, read-only): ibm_quantum/runs/replication_coupled/{plan.json, circuits.qpy,
round{1,2}_{basic,suppressed}/counts_*.json, runtime_details.json, runtime_metrics.json}.
Only the 9 coupled_v2 circuits (SBRC complexity_study family, instances coupled_8_400080x,
p = 1,2,3) are analysed. The 12 'independent_pairs' circuits of the same jobs are built on the
IJNM compact surrogate and are EXCLUDED by the originality rule (never decoded or scored here).

Profiles: basic (DD off, twirling off); suppressed (DD on with the server-default sequence, not
recorded; gate twirling 32 randomizations x 64 shots; measurement twirling off).
Confounds stated in the output: (i) DD and twirling switched on together; (ii) execution order:
the execution spans show basic ran BEFORE suppressed in both rounds (the submission order was
inverted in round 2, the execution order was not); (iii) both rounds lie in the same calibration
window (16.7 min apart). Statistics are exploratory; unit = circuit (n = 9, from 3 instances).

Usage: python hw_dd_reanalysis.py [--smoke]
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nm_core as K  # noqa: E402

SRC = K.REPO / 'ibm_quantum' / 'runs' / 'replication_coupled'
PROFILES = ['basic', 'suppressed']
SHOTS = 2048


def spans(folder):
    txt = (folder / 'runtime_details.json').read_text(encoding='utf-8')
    m = re.search(r"start='([^']+)', stop='([^']+)', size=(\d+)", txt)
    kind = re.search(r'ExecutionSpans\(\[(\w+)', txt).group(1)
    met = K.load(folder / 'runtime_metrics.json')
    job = K.load(folder / 'job.json')
    return dict(span_start_utc=m.group(1), span_stop_utc=m.group(2), span_size=int(m.group(3)), span_type=kind,
                created_utc=met['timestamps']['created'], running_utc=met['timestamps']['running'],
                finished_utc=met['timestamps']['finished'], quantum_seconds=met.get('usage', {}).get('quantum_seconds'),
                job_id=job['job_id'], options=job.get('options'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    out = K.RESULTS / ('smoke' if args.smoke else 'full') / 'hw_dd'
    man = K.Manifest(__file__, vars(args), dict(bootstrap=20261213), out,
                     extra_inputs=[f'ibm_quantum/runs/replication_coupled/round{r}_{p}/counts_000.json'
                                   for r in (1, 2) for p in PROFILES])
    t0 = time.time()
    plan = K.load(SRC / 'plan.json')
    keep = [i for i, r in enumerate(plan) if r.get('kind') == 'coupled_v2']
    for i in keep:
        K.assert_sbrc_name(plan[i]['id'])
        assert plan[i]['id'].startswith('coupled_8_'), plan[i]['id']
    excluded = len(plan) - len(keep)
    if args.smoke:
        keep = keep[:3]
    from qiskit import qpy
    with open(SRC / 'circuits.qpy', 'rb') as f:
        circuits = qpy.load(f)
    timing = {f'round{r}_{p}': spans(SRC / f'round{r}_{p}') for r in (1, 2) for p in PROFILES}
    rows = []
    for i in keep:
        r = plan[i]
        payload = r['payload']
        m = K.payload_model(payload)
        e = K.ch.all_energies(m)
        valid = K.feasibility_mask(payload)
        inst = K.Instance(r['id'], 'offloading', 'coupled_v2', m, e, valid, float(e[valid].min()), payload)
        cp = K.compact(circuits[i])
        ideal = K.ideal_probs_compact(cp)
        # sanity: ideal p_optimal equals the archived ideal summary
        p_opt_ideal = float(ideal[np.isclose(e, e.min(), rtol=0, atol=1e-7)].sum())
        assert abs(p_opt_ideal - r['ideal']['p_optimal']) < 1e-6, (r['id'], p_opt_ideal, r['ideal']['p_optimal'])
        floor = np.mean([0.5 * np.abs(np.random.default_rng(20261213 + k).multinomial(SHOTS, ideal) / SHOTS - ideal).sum()
                         for k in range(200)])
        im = K.quality_metrics(ideal, inst, ideal)
        for rnd in (1, 2):
            for prof in PROFILES:
                folder = SRC / f'round{rnd}_{prof}'
                p, total = K.bitprobs(K.load(folder / f'counts_{i:03d}.json'), m.qubits)
                assert total == SHOTS
                mm = K.quality_metrics(p, inst, ideal)
                q1 = valid & (e <= e.min() + 0.01 * abs(e.min()) + 1e-7)
                rows.append(dict(circuit=r['id'] + f'_p{r["depth"]}', instance=r['id'], depth=r['depth'],
                                 round=rnd, profile=prof, shots=total, **mm, p_quality1=float(p[q1].sum()),
                                 ideal_p_optimal=im['p_optimal'], ideal_p_quality5=im['p_quality5'],
                                 ideal_energy_quality=im['energy_quality'], ideal_p_feasible=im['p_feasible'],
                                 tv_shot_floor=float(floor), n2q=K.two_qubit_count(circuits[i]),
                                 executed_span_start=timing[f'round{rnd}_{prof}']['span_start_utc'],
                                 label='[HW]'))
    d = pd.DataFrame(rows)
    # cross-check against the archived results.csv (p_optimal must match exactly)
    mism = 0
    for rnd in (1, 2):
        for prof in PROFILES:
            arch = pd.read_csv(SRC / f'round{rnd}_{prof}' / 'results.csv')
            arch = arch[arch.kind == 'coupled_v2'].set_index(['id', 'depth'])
            for x in d[(d['round'] == rnd) & (d.profile == prof)].itertuples():
                mism += int(abs(arch.loc[(x.instance, x.depth), 'p_optimal'] - x.p_optimal) > 1e-12)
    assert mism == 0, f'{mism} p_optimal mismatches with archived results.csv'
    d.to_csv(out / 'hw_dd_per_circuit.csv', index=False)

    # Paired differences suppressed - basic
    metrics = ['p_optimal', 'p_feasible', 'p_quality5', 'energy_quality', 'tv_to_ideal']
    piv = d.pivot_table(index=['circuit', 'instance', 'depth', 'round'], columns='profile', values=metrics)
    diffs = pd.DataFrame({mt: piv[(mt, 'suppressed')] - piv[(mt, 'basic')] for mt in metrics}).reset_index()
    diffs.to_csv(out / 'hw_dd_paired_differences.csv', index=False)
    tests = []
    for mt in metrics:
        per_circ = diffs.groupby('circuit')[mt].mean()
        clusters = diffs.groupby('circuit').instance.first().loc[per_circ.index]
        w = K.wilcoxon_paired(per_circ.to_numpy())
        lo, hi = K.cluster_bootstrap_ci(per_circ.to_numpy(), clusters.to_numpy())
        pairs = diffs[mt].to_numpy()
        nz = pairs[np.abs(pairs) > 1e-12]
        sign_p = binomtest(int((nz > 0).sum()), len(nz)).pvalue if len(nz) else 1.0
        # round-to-round drift inside each profile (same circuits, ~16.7 min apart)
        drift = d.pivot_table(index=['circuit', 'profile'], columns='round', values=mt)
        tests.append(dict(metric=mt, unit='circuit (mean of 2 rounds)', n=w['n'], mean_diff=w['mean'],
                          cluster_boot_ci95_low=lo, cluster_boot_ci95_high=hi, suppressed_higher=w['positive'],
                          suppressed_lower=w['negative'], wilcoxon_p=w['p'], rank_biserial=w['rank_biserial'],
                          dz=w['dz'], pairs_round_level=len(pairs), pairs_higher=int((pairs > 1e-12).sum()),
                          pairs_lower=int((pairs < -1e-12).sum()), sign_test_p_pairs=float(sign_p),
                          mean_abs_round_drift_basic=float((drift.xs('basic', level=1)[2] - drift.xs('basic', level=1)[1]).abs().mean()),
                          mean_abs_round_drift_suppressed=float((drift.xs('suppressed', level=1)[2] - drift.xs('suppressed', level=1)[1]).abs().mean()),
                          label='[HW] exploratory'))
    t = pd.DataFrame(tests)
    t['holm_p'] = K.holm(t.wilcoxon_p.to_numpy())
    t.to_csv(out / 'hw_dd_tests.csv', index=False)
    # Per-circuit shot-level test of p_optimal (exploratory; shots within a job are not a replicate unit)
    shot = []
    for x in diffs.itertuples():
        b = d[(d.circuit == x.circuit) & (d['round'] == x.round) & (d.profile == 'basic')].iloc[0]
        s = d[(d.circuit == x.circuit) & (d['round'] == x.round) & (d.profile == 'suppressed')].iloc[0]
        kb, ks = round(b.p_optimal * SHOTS), round(s.p_optimal * SHOTS)
        shot.append(dict(circuit=x.circuit, round=x.round, basic_hits=kb, suppressed_hits=ks,
                         fisher_p=float(fisher_exact([[kb, SHOTS - kb], [ks, SHOTS - ks]]).pvalue)))
    sh = pd.DataFrame(shot)
    sh['holm_p'] = K.holm(sh.fisher_p.to_numpy())
    sh.to_csv(out / 'hw_dd_shot_level_fisher.csv', index=False)
    order = pd.DataFrame([dict(job=k, **{kk: vv for kk, vv in v.items() if kk != 'options'},
                               options=str(v['options'])) for k, v in timing.items()])
    order = order.sort_values('span_start_utc')
    order['execution_rank'] = range(1, len(order) + 1)
    order.to_csv(out / 'hw_dd_execution_order.csv', index=False)
    confound = dict(
        excluded_independent_pairs_circuits=excluded,
        execution_order=order[['job', 'span_start_utc', 'span_stop_utc', 'span_type']].to_dict('records'),
        basic_before_suppressed_in_both_rounds=bool(all(
            timing[f'round{r}_basic']['span_start_utc'] < timing[f'round{r}_suppressed']['span_start_utc'] for r in (1, 2))),
        statement=('Execution-order confound: in BOTH rounds the basic job executed before the suppressed job '
                   '(execution spans), although submission order was inverted in round 2. Both rounds ran in the '
                   'same calibration window. DD and gate twirling were enabled together and the DD sequence was '
                   'not recorded. Any suppressed-basic difference is therefore confounded with execution order/'
                   'time-within-window and cannot be attributed to DD or to twirling separately.'))
    K.json_dump(out / 'hw_dd_confound.json', confound)
    print(t.round(5).to_string())
    print(order[['job', 'span_start_utc', 'span_type', 'execution_rank']].to_string())
    print('basic_before_suppressed_in_both_rounds', confound['basic_before_suppressed_in_both_rounds'])
    man.finish(circuits=len(keep), excluded_ijnm_circuits=excluded, wall_s=time.time() - t0)


if __name__ == '__main__':
    main()
