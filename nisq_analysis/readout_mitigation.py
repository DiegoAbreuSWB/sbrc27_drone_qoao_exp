"""Offline readout-error mitigation (REM) of the expanded round-1 physical counts.

No new QPU execution. Each classical bit is mapped to the physical qubit that was
measured (from the submitted ISA circuits). The per-qubit assignment matrix
A_q = [[1-P(1|0), P(0|1)], [P(1|0), 1-P(0|1)]] is taken from an IBM calibration
snapshot; the tensored inverse is applied and the result is projected onto the
probability simplex (Euclidean projection, Smolin-Gambetta-Smith style).

Caveat: only two distinct readout calibrations exist offline: 2026-11-08 04:53 -03
(in snapshots S4/S5, ~27 h before execution) and 2026-11-06 22:20 -03 (S1-S3,
~57 h before). REM with fresh calibration circuits would require new QPU time.
Validation metrics: per-bit marginal error against the exact ideal marginals
(low shot noise) and total-variation distance with its pure shot-noise floor.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common as C

sys.path.insert(0, str(C.REPO / 'effectiveness_study'))
from hardware import H, bitprobs, ch, decode, feasibility_mask, load, qa  # noqa: E402

SNAPS = {'S5': 'primary: readout calibration 2026-11-08 04:53 -03 (~27 h before execution)',
         'S3': 'sensitivity: readout calibration 2026-11-06 22:20 -03 (~57 h before execution)'}


def project_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - theta, 0)


def mitigate(p, phys, cal):
    """p indexed by integer whose bit k is classical bit k (Qiskit little-endian)."""
    n = len(phys)
    t = p.reshape((2,) * n)  # axis j <-> bit n-1-j
    for k, q in enumerate(phys):
        a = np.array([[1 - cal.p01[q], cal.p10[q]], [cal.p01[q], 1 - cal.p10[q]]])
        t = np.moveaxis(np.tensordot(np.linalg.inv(a), t, axes=([1], [n - 1 - k])), 0, n - 1 - k)
    return project_simplex(t.reshape(-1))


def marginals(p, n):
    idx = np.arange(len(p))
    return np.array([p[(idx >> k) & 1 == 1].sum() for k in range(n)])


def tv_shot_floor(ideal, shots=1024, draws=40, seed=20261213):
    rng = np.random.default_rng(seed)
    return float(np.mean([0.5 * np.abs(rng.multinomial(shots, ideal / ideal.sum()) / shots - ideal).sum()
                          for _ in range(draws)]))


def metrics(pdist, e, valid, reference, idx):
    good = valid[idx] & (e[idx] <= reference * 1.05 + 1e-7)
    opt = valid[idx] & (np.abs(e[idx] - reference) < 1e-7)
    return dict(p_quality5=float(pdist[good].sum()), p_optimal=float(pdist[opt].sum()),
                p_feasible=float(pdist[valid[idx]].sum()))


def main():
    C.OUT.mkdir(exist_ok=True)
    plan = load(H / 'plan.json')
    order = load(H / 'round1/order.json')
    circuits = C.load_campaign_circuits('expanded_round1')
    cals = {k: C.load_snapshot(k) for k in SNAPS}
    rows = []
    for pub, index in enumerate(order):
        r = plan[index]
        m = decode(r)
        e = ch.all_energies(m)
        valid = feasibility_mask(r['payload']) if r['problem'] == 'offloading' else np.ones(len(e), bool)
        reference = float(e[valid].min())
        ref = ch.local_refinement_map(e, m.qubits)
        p, total = bitprobs(load(H / f'round1/counts_{pub:03d}.json'), m.qubits)
        phys = C.measured_physical_qubits(circuits[pub])
        assert len(phys) == m.qubits
        ideal = np.abs(qa.state(m, r['gammas'], r['betas'], energies=e, start=r['start'])) ** 2
        floor = tv_shot_floor(ideal)
        ideal_marg = marginals(ideal, m.qubits)
        sources = [('IBM', p)] + [(f'IBM+REM[{k}]', mitigate(p, phys, cals[k])) for k in SNAPS] + [('Ideal', ideal)]
        for source, pdist in sources:
            for label, idx in [('raw', np.arange(len(e))), ('local', ref)]:
                rows.append(dict(instance=r['instance'], problem=r['problem'], ansatz=r['ansatz'], depth=r['depth'],
                                 refinement=label, source=source, measured_physical=' '.join(map(str, phys)),
                                 tv_to_ideal=float(0.5 * np.abs(pdist - ideal).sum()), tv_shot_floor=floor,
                                 marginal_error=float(np.mean(np.abs(marginals(pdist, m.qubits) - ideal_marg))),
                                 **metrics(pdist, e, valid, reference, idx)))
    d = pd.DataFrame(rows)
    d.to_csv(C.OUT / 'rem_per_circuit.csv', index=False)

    summary = (d.groupby(['problem', 'ansatz', 'depth', 'refinement', 'source'])
               [['p_quality5', 'p_optimal', 'p_feasible', 'tv_to_ideal', 'tv_shot_floor', 'marginal_error']].mean().reset_index())
    summary.to_csv(C.OUT / 'rem_summary.csv', index=False)

    # Paired effect of REM per instance (raw refinement only): quality and distance to ideal.
    tests = []
    raw = d[d.refinement == 'raw']
    for k in SNAPS:
        for (problem, ansatz, depth), g in raw.groupby(['problem', 'ansatz', 'depth']):
            base = g[g.source == 'IBM'].set_index('instance')
            rem = g[g.source == f'IBM+REM[{k}]'].set_index('instance').loc[base.index]
            for metric in ['p_quality5', 'marginal_error', 'tv_to_ideal']:
                diff = (rem[metric] - base[metric]).to_numpy()
                tests.append(dict(snapshot=k, problem=problem, ansatz=ansatz, depth=depth, metric=metric,
                                  n_instances=len(diff), mean_difference=float(diff.mean()),
                                  improved=int((diff > 1e-12).sum() if metric == 'p_quality5' else (diff < -1e-12).sum()),
                                  wilcoxon_p=float(wilcoxon(diff).pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0))
    t = pd.DataFrame(tests)
    # Holm within each (snapshot, metric) family of 12 comparisons.
    t['holm_p'] = np.nan
    for _, g in t.groupby(['snapshot', 'metric']):
        running = 0.0
        for rank, i in enumerate(g.sort_values('wilcoxon_p').index):
            running = max(running, min(1.0, (len(g) - rank) * t.loc[i, 'wilcoxon_p']))
            t.loc[i, 'holm_p'] = running
    t.to_csv(C.OUT / 'rem_paired_tests.csv', index=False)

    # Does REM change the depth conclusion (p=1,2 vs p=0, standard, raw)?
    dep = []
    for source in ['IBM', 'IBM+REM[S5]', 'Ideal']:
        for problem in ['offloading', 'channels']:
            w = raw[(raw.source == source) & (raw.problem == problem) & (raw.ansatz == 'standard')].pivot(
                index='instance', columns='depth', values='p_quality5')
            for depth in [1, 2]:
                diff = (w[depth] - w[0]).to_numpy()
                dep.append(dict(source=source, problem=problem, depth=depth, mean_gain_vs_p0=float(diff.mean()),
                                wins=int((diff > 0).sum()), n=len(diff),
                                wilcoxon_p=float(wilcoxon(diff).pvalue) if np.any(diff) else 1.0))
    pd.DataFrame(dep).to_csv(C.OUT / 'rem_depth_effect.csv', index=False)

    # Sanity: unmitigated numbers must equal the published round-1 analysis.
    pub = pd.read_csv(C.REPO / 'effectiveness_study/results/ibm_analysis_2026_11_09/per_circuit_comparison.csv')
    pub = pub[pub.source == 'IBM'][['instance', 'ansatz', 'depth', 'refinement', 'p_quality5']]
    mine = d[d.source == 'IBM'][['instance', 'ansatz', 'depth', 'refinement', 'p_quality5']]
    merged = pub.merge(mine, on=['instance', 'ansatz', 'depth', 'refinement'])
    assert len(merged) == 240 and np.allclose(merged.p_quality5_x, merged.p_quality5_y), 'baseline mismatch'
    print('baseline reproduces published IBM metrics: 240/240 rows')
    view = summary[(summary.refinement == 'raw') & (summary.ansatz == 'standard')]
    print(view.pivot_table(index=['problem', 'depth'], columns='source', values=['p_quality5', 'marginal_error', 'tv_to_ideal']).round(4).to_string())
    print(view.groupby(['problem', 'depth'])['tv_shot_floor'].mean().round(4).to_string())
    print(t[(t.metric != 'tv_to_ideal')].round(4).to_string())


if __name__ == '__main__':
    main()
