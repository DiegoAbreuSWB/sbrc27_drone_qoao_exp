"""EXP-02 analysis (pre-registered in exp02_ibm/preregistration.json). Reads only collected files; no IBM calls.

Usage: python exp02_ibm/analyze.py --tag D1
Outputs: exp02_ibm/runs/<tag>/analysis/{per_circuit.csv, per_instance.csv, tests.csv, e1_vs_r1.csv, summary.json}
All numbers are [HW] (ibm_fez counts) unless the column says otherwise ('ideal' = exact statevector).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'effectiveness_study'))
sys.path.insert(0, str(REPO / 'nisq_analysis'))
import hardware as HW  # noqa: E402

PAIRS = {'H_A': ('C_esp_cz', 'A_S0'), 'H_B': ('C_esp_cz', 'B_default_cz'), 'H_C': ('Bf_default_frac', 'B_default_cz'),
         'H_D': ('D_esp_frac', 'Bf_default_frac'), 'H_E': ('E_dur_frac', 'D_esp_frac'),
         'H_F_C': ('C_esp_cz', 'C_esp_cz_staleD1'), 'H_F_D': ('D_esp_frac', 'D_esp_frac_staleD1')}  # H_F: D2 only
R1 = REPO / 'effectiveness_study' / 'results' / 'hardware'


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def case(row):
    m = HW.decode(row)
    e = HW.ch.all_energies(m)
    valid = HW.feasibility_mask(row['payload']) if row['problem'] == 'offloading' else np.ones(len(e), bool)
    ref = float(e[valid].min())
    ideal = np.abs(HW.qa.state(m, row['gammas'], row['betas'], energies=e, start=row['start'])) ** 2
    refine = HW.ch.local_refinement_map(e, m.qubits)
    return m, e, valid, ref, ideal, refine


def metrics(p, e, valid, ref, ideal, refine):
    good = valid & (e <= ref * 1.05 + 1e-7)
    pc = np.clip(p, 0, None)
    pc = pc / pc.sum() if pc.sum() > 0 else pc
    out = dict(F=float(p @ ideal / (ideal @ ideal)), p_quality5=float(p[good].sum()),
               tv=float(0.5 * np.abs(pc - ideal).sum()), expected_cost=float(pc @ e))
    # same classical refinement for every arm: each sample is mapped to its local-refinement image
    pr = np.zeros_like(pc)
    np.add.at(pr, refine, pc)
    out['p_quality5_refined'] = float(pr[good].sum())
    return out


def rem_matrices(plan, counts):
    """Per-physical-qubit readout confusion from the in-job calibration circuits (tensored model)."""
    qubits = plan['rem_qubits']
    states = plan['rem_states']
    rem_counts = counts[plan['unique_circuits']:]
    n = len(qubits)
    e01 = np.zeros(n)  # P(read 1 | prep 0)
    e10 = np.zeros(n)  # P(read 0 | prep 1)
    n0 = np.zeros(n)
    n1 = np.zeros(n)
    for s, c in zip(states, rem_counts):
        for bits, k in c.items():
            b = bits.replace(' ', '')[::-1]  # little-endian: b[j] = clbit j
            for j in range(n):
                if s[j] == 0:
                    n0[j] += k
                    e01[j] += k * (b[j] == '1')
                else:
                    n1[j] += k
                    e10[j] += k * (b[j] == '0')
    return {q: (e01[j] / n0[j], e10[j] / n1[j]) for j, q in enumerate(qubits)}


def mitigate(p, phys, conf):
    n = len(phys)
    t = p.reshape((2,) * n)
    for j, q in enumerate(phys):
        a, b = conf[q]
        minv = np.linalg.inv(np.array([[1 - a, b], [a, 1 - b]]))
        axis = n - 1 - j  # bit j of the integer index lives on axis n-1-j (C order)
        t = np.moveaxis(np.tensordot(minv, np.moveaxis(t, axis, 0), axes=(1, 0)), 0, axis)
    return t.reshape(-1)


def holm(ps):
    order = np.argsort(ps)
    out = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def paired_tests(inst, metric, label):
    rows = []
    for h, (a, b) in PAIRS.items():
        w = inst.pivot(index='instance', columns='arm', values=metric)
        if a not in w or b not in w:
            continue
        d = (w[a] - w[b]).dropna().to_numpy(copy=True)
        d[np.abs(d) < 1e-12] = 0.0
        boot = np.random.default_rng(20261214).choice(d, (10000, len(d)), replace=True).mean(axis=1)
        p = float(wilcoxon(d, zero_method='pratt').pvalue) if np.any(d) else 1.0
        rows.append(dict(hypothesis=h, a=a, b=b, metric=metric, mitigation=label, n_instances=len(d),
                         mean_a=float(w[a].mean()), mean_b=float(w[b].mean()), mean_diff=float(d.mean()),
                         ci_low=float(np.quantile(boot, .025)), ci_high=float(np.quantile(boot, .975)),
                         wins_a=int((d > 0).sum()), ties=int((d == 0).sum()), losses_a=int((d < 0).sum()), p=p))
    if rows:
        ps = holm(np.array([r['p'] for r in rows]))
        for r, ph in zip(rows, ps):
            r['p_holm'] = float(ph)
    return rows


def main(tag):
    run = HERE / 'runs' / tag
    out = run / 'analysis'
    out.mkdir(exist_ok=True)
    plan = load(run / 'plan.json')
    counts = load(run / 'counts_raw.json')
    rows = load(R1 / 'plan.json')
    order = plan['submission_order']
    pos = {u: k for k, u in enumerate(order)}  # unique index -> PUB position
    conf = rem_matrices(plan, counts)
    from qiskit import qpy
    with (run / 'circuits.qpy').open('rb') as f:
        circs = qpy.load(f)
    import common as CM
    cache, recs = {}, []
    for m in plan['mapping']:
        if m.get('unique_index') is None:
            continue
        pi = m['plan_index']
        r = rows[pi]
        if pi not in cache:
            cache[pi] = case(r)
        mm, e, valid, ref, ideal, refine = cache[pi]
        k = pos[m['unique_index']]
        p, total = HW.bitprobs(counts[k], mm.qubits)
        phys = CM.measured_physical_qubits(circs[k])
        base = dict(plan_index=pi, instance=r['instance'], problem=r['problem'], ansatz=r['ansatz'], depth=int(r['depth']),
                    arm=m['arm'], unique_index=m['unique_index'], pub=k, shots=total, physical=' '.join(map(str, phys)))
        for label, dist in (('raw', p), ('rem', mitigate(p, phys, conf))):
            recs.append(dict(base, mitigation=label, **metrics(dist, e, valid, ref, ideal, refine)))
        if label == 'rem' and m['arm'] == 'A_S0':
            pass
    for pi, (mm, e, valid, ref, ideal, refine) in cache.items():  # ideal reference rows
        r = rows[pi]
        recs.append(dict(plan_index=pi, instance=r['instance'], problem=r['problem'], ansatz=r['ansatz'],
                         depth=int(r['depth']), arm='ideal', mitigation='ideal', **metrics(ideal, e, valid, ref, ideal, refine)))
    pc = pd.DataFrame(recs)
    pc.to_csv(out / 'per_circuit.csv', index=False)
    main_arms = pc[pc.depth >= 1]
    inst = main_arms.groupby(['instance', 'problem', 'arm', 'mitigation'], as_index=False)[
        ['F', 'p_quality5', 'p_quality5_refined', 'tv', 'expected_cost']].mean()
    inst.to_csv(out / 'per_instance.csv', index=False)
    tests = []
    for label in ('raw', 'rem'):
        sub = inst[inst.mitigation == label]
        for metric in ('F', 'p_quality5', 'p_quality5_refined', 'tv'):
            tests += paired_tests(sub, metric, label)
    tests = pd.DataFrame(tests)
    tests.to_csv(out / 'tests.csv', index=False)
    # E1: same 120 R1 ISA circuits, Nov 9 vs today
    r1_order = load(R1 / 'round1' / 'order.json')
    e1 = []
    for m in plan['mapping']:
        if m['arm'] not in ('A_S0', 'E1_p0') or m.get('unique_index') is None:
            continue
        pi = m['plan_index']
        r = rows[pi]
        if pi not in cache:
            cache[pi] = case(r)
        mm, e, valid, ref, ideal, refine = cache[pi]
        old, _ = HW.bitprobs(load(R1 / 'round1' / f'counts_{r1_order.index(pi):03d}.json'), mm.qubits)
        new, _ = HW.bitprobs(counts[pos[m['unique_index']]], mm.qubits)
        mo, mn = metrics(old, e, valid, ref, ideal, refine), metrics(new, e, valid, ref, ideal, refine)
        e1.append(dict(plan_index=pi, instance=r['instance'], problem=r['problem'], ansatz=r['ansatz'], depth=int(r['depth']),
                       **{f'{k}_R1': v for k, v in mo.items()}, **{f'{k}_{plan["tag"]}': v for k, v in mn.items()}))
    e1 = pd.DataFrame(e1)
    e1.to_csv(out / 'e1_vs_r1.csv', index=False)
    e1i = e1.groupby('instance')[[c for c in e1.columns if c.startswith(('F_', 'p_quality5_'))]].mean()
    e1_tests = {}
    for k in ('F', 'p_quality5', 'p_quality5_refined'):
        d = (e1i[f'{k}_{plan["tag"]}'] - e1i[f'{k}_R1']).to_numpy()
        e1_tests[k] = dict(mean_R1=float(e1i[f'{k}_R1'].mean()), mean_new=float(e1i[f'{k}_{plan["tag"]}'].mean()),
                           mean_diff=float(d.mean()), p=float(wilcoxon(d, zero_method='pratt').pvalue) if np.any(d) else 1.0,
                           n_instances=len(d))
    summ = dict(tag=tag, arms_mean=inst.groupby(['mitigation', 'arm'])[['F', 'p_quality5', 'p_quality5_refined', 'tv']]
                .mean().reset_index().to_dict('records'),
                tests_primary=tests[(tests.metric == 'F') & (tests.mitigation == 'raw')].to_dict('records') if len(tests) else [],
                e1=e1_tests, rem_qubits=len(conf),
                rem_mean_error=float(np.mean([(a + b) / 2 for a, b in conf.values()])))
    (out / 'summary.json').write_text(json.dumps(summ, indent=1), encoding='utf-8')
    print(json.dumps(summ, indent=1)[:4000])


def simulate(tag):
    """[SIM-R] density-matrix simulation of every EXECUTED unique circuit under the calibration in force at
    execution (unfitted = raw snapshot errors; fitted = nisq_analysis/results/v3/noise_fit.json parameters)."""
    import noise_calibration as NC
    import swapnet as SN
    import common as CM
    from qiskit import qpy
    run = HERE / 'runs' / tag
    out = run / 'analysis'
    out.mkdir(exist_ok=True)
    plan = load(run / 'plan.json')
    props = load(run / 'calibration_at_execution.json')
    cal = CM.Calibration(props)
    tg, frac_t, cal2, _ = SN.build_targets(cal)
    fit = load(REPO / 'nisq_analysis/results/v3/noise_fit.json')['parameters']
    rows = load(R1 / 'plan.json')
    with (run / 'circuits.qpy').open('rb') as f:
        circs = qpy.load(f)
    pos = {u: k for k, u in enumerate(plan['submission_order'])}
    first = {}
    for m in plan['mapping']:
        if m.get('unique_index') is not None and m['arm'] != 'E1_p0':
            first.setdefault(m['unique_index'], m['plan_index'])
    recs, cache = [], {}
    for n, (u, pi) in enumerate(sorted(first.items())):
        isa = circs[pos[u]]
        is_frac = any(i.operation.name == 'rzz' for i in isa.data)
        if pi not in cache:
            cache[pi] = case(rows[pi])
        mm, e, valid, ref, ideal, refine = cache[pi]
        for world, params in (('unfitted', None), ('fitted', fit)):
            try:
                p = NC.simulate(isa, frac_t if is_frac else tg, cal2, params=params,
                                key=f'{tag}-exec-{world}-{"frac" if is_frac else "cz"}')
                recs.append(dict(unique_index=u, plan_index=pi, world=world, error=None, **metrics(p, e, valid, ref, ideal, refine)))
            except Exception as ex:  # noqa: BLE001 (recorded, e.g. an element inoperable at execution)
                recs.append(dict(unique_index=u, plan_index=pi, world=world, error=repr(ex)[:200]))
        if n % 25 == 0:
            print(f'simulated {n + 1}/{len(first)}', flush=True)
    pd.DataFrame(recs).to_csv(out / 'sim_at_execution.csv', index=False)
    print('written', out / 'sim_at_execution.csv')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='D1')
    ap.add_argument('--simulate', action='store_true', help='[SIM-R] simulate executed circuits at the execution calibration')
    a = ap.parse_args()
    simulate(a.tag) if a.simulate else main(a.tag)
