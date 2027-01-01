"""Phase 10: when can dynamical decoupling help?  [SIM-R]

Circuits: ideal-sim optimized angles, p in {1,2}, 20 SBRC hardware-plan instances, compiled
noise-aware on the S5 Target (inoperable elements removed). Each is scheduled ALAP with
(a) plain delays, (b) XX and (c) XY4 sequences (qiskit PadDynamicalDecoupling; leading idle
windows of qubits still in |0> are skipped, as in the IBM default). Noise: S5 gate errors
(depolarizing complement + thermal relaxation, DD pulses included with the x/sx error and
24 ns duration), Markovian thermal relaxation on every idle window (RelaxationNoisePass), no
readout error (readout does not interact with DD). Optional SYNTHETIC static ZZ crosstalk:
H = 2*pi*(zeta/4) Z_i Z_j on every operable coupler between two active qubits, applied
continuously in time slices between instruction start times (gates instantaneous at their
start; ZZ during a pair's own CZ is not removed: a simplification, stated in the report).
The zeta sweep is synthetic; no ZZ value of ibm_fez is claimed.

Usage: python dd_simulation.py [--smoke] [--workers 4]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nm_core as K  # noqa: E402

ZETAS_HZ = [0.0, 10e3, 30e3, 100e3, 300e3]
DD_VARIANTS = ['none', 'XX', 'XY4']
SPEC = K.NoiseSpec('dd_S5_gates_idle', 'complement', 'complement', 'thermal', 'thermal', False)
COHERENT_ONLY = K.NoiseSpec('zz_only_no_relaxation', label='[SIM-R] coherent ZZ only')
STATE = {}


def setup():
    STATE['dev'] = K.Device('S5')
    STATE['builder'] = K.NoiseBuilder(STATE['dev'])
    STATE['insts'] = {i.name: i for i in K.hardware_plan_instances()}


def add_static_zz(cp, dev, zeta_hz):
    """Time-sliced static ZZ between active coupled qubits (returns a new small circuit)."""
    if zeta_hz == 0:
        return cp.circuit, 0
    pos = {p: i for i, p in enumerate(cp.phys)}
    pairs = [(pos[a], pos[b]) for a, b in dev.edges if a in pos and b in pos]
    order = sorted(range(len(cp.circuit.data)), key=lambda k: cp.starts[k])  # stable
    times = sorted(set(cp.starts) | {cp.total_dt})
    out = QuantumCircuit(cp.circuit.num_qubits)
    k = 0
    for j, t in enumerate(times):
        while k < len(order) and cp.starts[order[k]] == t:
            inst = cp.circuit.data[order[k]]
            out.append(inst.operation, inst.qubits)
            k += 1
        if j + 1 < len(times):
            theta = np.pi * zeta_hz * (times[j + 1] - t) * dev.dt  # RZZ(theta)=exp(-i theta ZZ/2)
            for a, b in pairs:
                out.rzz(theta, a, b)
    assert k == len(order)
    return out, len(pairs)


def process(task):
    t0 = time.time()
    dev, b = STATE['dev'], STATE['builder']
    inst = STATE['insts'][task['instance']]
    g, bt = task['gammas'], task['betas']
    isa = K.compile_noise_aware(K.qa.circuit(inst.model, g, bt, None, measure=True), dev)
    ideal = K.ideal_probs_logical(inst, g, bt)
    rows = []
    for dd in DD_VARIANTS:
        sch = K.schedule(isa, dev, None if dd == 'none' else dd)
        dev.check_operable(sch)
        cp = K.compact(sch, dev, scheduled=True)
        tv_eq = float(0.5 * np.abs(K.ideal_probs_compact(cp) - ideal).sum())
        assert tv_eq < 1e-5, f'DD circuit not equivalent: {tv_eq}'
        n_pulses = sum(1 for i in cp.circuit.data if i.operation.name in ('x', 'y')) - \
            sum(1 for i in K.compact(K.schedule(isa, dev), dev, True).circuit.data if i.operation.name in ('x', 'y'))
        for zeta in ZETAS_HZ:
            circ, npairs = add_static_zz(cp, dev, zeta)
            specs = [SPEC] + ([COHERENT_ONLY] if zeta in (30e3, 100e3) else [])
            for spec in specs:
                p = K.simulate(cp, spec, b, circuit=circ)
                m = K.quality_metrics(p, inst, ideal)
                rows.append(dict(instance=inst.name, problem=inst.problem, depth=task['depth'], dd=dd,
                                 zeta_hz=zeta, noise=spec.name, zz_pairs=npairs, dd_pulses=n_pulses,
                                 duration_ns=K.duration_ns(cp, dev), n2q=K.two_qubit_count(isa),
                                 tv_noiseless_check=tv_eq,
                                 label='[SIM-R] synthetic ZZ' if zeta > 0 else '[SIM-R]', **m))
    return task['key'], rows, time.time() - t0


def analyze(out):
    d = pd.read_csv(out / 'dd_per_circuit.csv')
    tests = []
    for noise in sorted(d.noise.unique()):
        for zeta in sorted(d[d.noise == noise].zeta_hz.unique()):
            g = d[(d.noise == noise) & (d.zeta_hz == zeta)]
            for metric in ['tv_to_ideal', 'p_quality5', 'energy_quality']:
                w = g.pivot_table(index=['instance', 'depth'], columns='dd', values=metric).groupby(level=0).mean()
                for dd in ['XX', 'XY4']:
                    if dd not in w:
                        continue
                    diff = (w[dd] - w['none']).to_numpy()
                    r = K.wilcoxon_paired(diff)
                    lo, hi = K.bootstrap_ci(diff)
                    tests.append(dict(hypothesis='H10', noise=noise, zeta_hz=zeta, metric=metric,
                                      comparison=f'{dd} - none', n=r['n'], mean_diff=r['mean'], ci95_low=lo,
                                      ci95_high=hi, dd_lower=r['negative'], dd_higher=r['positive'],
                                      wilcoxon_p=r['p'], rank_biserial=r['rank_biserial'], dz=r['dz'],
                                      label='[SIM-R] synthetic ZZ' if zeta > 0 else '[SIM-R]'))
    t = pd.DataFrame(tests)
    t['holm_p'] = np.nan
    for _, g in t.groupby(['noise', 'metric']):
        t.loc[g.index, 'holm_p'] = K.holm(g.wilcoxon_p.to_numpy())
    t.to_csv(out / 'dd_tests.csv', index=False)
    summ = d.groupby(['problem', 'noise', 'zeta_hz', 'dd'])[['tv_to_ideal', 'p_quality5', 'energy_quality',
                                                             'dd_pulses', 'duration_ns']].mean().reset_index()
    summ.to_csv(out / 'dd_summary.csv', index=False)
    print(t[t.metric == 'tv_to_ideal'].round(5).to_string())
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--analyze-only', action='store_true')
    args = ap.parse_args()
    mode = 'smoke' if args.smoke else 'full'
    out = K.RESULTS / mode / 'dd'
    out.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        analyze(out)
        return
    angles = K.load(K.RESULTS / mode / 'angles' / 'angles.json')
    depths = [1] if args.smoke else [1, 2]
    tasks = [dict(key=f"{r['instance']}|{r['depth']}", instance=r['instance'], depth=r['depth'],
                  gammas=r['gammas'], betas=r['betas'])
             for r in angles['rows'] if r['scheme'] == 'opt' and r['depth'] in depths]
    man = K.Manifest(__file__, vars(args), dict(transpiler=[9700000, 9700001, 9700002]), out,
                     extra_inputs=['noise_mitigation/preregistration.json',
                                   f'noise_mitigation/results/{mode}/angles/angles.json'])
    man.data.update(zetas_hz=ZETAS_HZ, dd_variants=DD_VARIANTS, noise=SPEC.__dict__)
    man.write()
    ck = out / 'checkpoint.jsonl'
    done = {}
    if ck.exists():
        for line in ck.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            done[item['key']] = item['rows']
    todo = [t for t in tasks if t['key'] not in done]
    todo.sort(key=lambda t: (-t['depth'], t['instance'].startswith('offloading')))
    t0 = time.time()
    print(f'{len(done)} done, {len(todo)} to run', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup) as pool:
        for k, (key, rows, dt) in enumerate(pool.map(process, todo), 1):
            done[key] = rows
            with ck.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(key=key, rows=rows)) + '\n')
            print(f'[{k}/{len(todo)}] {key} {dt:.1f}s total {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame([r for rows in done.values() for r in rows]).to_csv(out / 'dd_per_circuit.csv', index=False)
    t = analyze(out)
    man.finish(circuits=len(tasks), wall_s=time.time() - t0, tests=len(t))


if __name__ == '__main__':
    main()
