"""Phase 10: when does Pauli twirling of CZ gates matter?  [SIM-R]

Error model (synthetic, clearly labelled): every CZ is followed by a COHERENT controlled-phase
over-rotation CPhase(delta) = e^{i delta/4} RZ_a(delta/2) RZ_b(delta/2) RZZ(-delta/2).
Pauli twirling conjugates this error by a random 2-qubit Pauli; because the error is diagonal,
only the X/Y components matter and they flip the signs s_a, s_b of the Z terms:
  U_s = RZ_a(s_a delta/2) RZ_b(s_b delta/2) RZZ(-s_a s_b delta/2),   s_a, s_b uniform in {+1,-1}.
Variants per circuit and delta:
  coherent  : s_a = s_b = +1 for every CZ (no twirling), statevector;
  twirl_K32 : average of K=32 random twirl instances (independent signs per CZ occurrence),
              like num_randomizations=32 on IBM Runtime; statevector each;
  twirl_exact: the K -> infinity limit, i.e. the Pauli channel sum_P |c_P|^2 P rho P
              (implemented as the uniform mixture of the four U_s), density matrix.
Twirling frames are assumed perfect (in hardware they are merged into neighbouring 1q layers).
Optional background: S5 stochastic gate noise (depolarizing complement + thermal relaxation,
no idle, no readout) added to the coherent / exact-twirl variants for two delta values.
Circuits: ideal-sim optimized angles, p in {1,2,3}, 20 SBRC hardware-plan instances.

Usage: python twirling_simulation.py [--smoke] [--workers 4]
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
from qiskit.quantum_info import Operator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nm_core as K  # noqa: E402

DELTAS = [0.01, 0.03, 0.1, 0.3]
BACKGROUND_DELTAS = [0.03, 0.1]
K_TWIRL = 32
SEED = 9730000
BACKGROUND = K.NoiseSpec('S5_gate_only_noreadout', 'complement', 'complement', 'thermal', 'none', False)
STATE = {}


def setup():
    STATE['dev'] = K.Device('S5')
    STATE['builder'] = K.NoiseBuilder(STATE['dev'])
    STATE['insts'] = {i.name: i for i in K.hardware_plan_instances()}


def error_unitary(delta, sa, sb):
    qc = QuantumCircuit(2)
    qc.rz(sa * delta / 2, 0)
    qc.rz(sb * delta / 2, 1)
    qc.rzz(-sa * sb * delta / 2, 0, 1)
    return Operator(qc).data


def with_errors(circ, delta, signs=None, channel=None):
    """Insert the over-rotation after every CZ: fixed signs (coherent/twirl instance) or a channel."""
    out = QuantumCircuit(circ.num_qubits)
    k = 0
    for inst in circ.data:
        out.append(inst.operation, inst.qubits)
        if inst.operation.name == 'cz':
            a, b = inst.qubits
            if channel is not None:
                out.append(channel, [a, b])
            else:
                sa, sb = signs[k] if signs is not None else (1, 1)
                out.rz(sa * delta / 2, a)
                out.rz(sb * delta / 2, b)
                out.rzz(-sa * sb * delta / 2, a, b)
            k += 1
    return out


def sv_probs(circs, measured):
    from qiskit_aer import AerSimulator
    from qiskit_aer.library import SaveProbabilities
    sim = AerSimulator(method='statevector', max_parallel_threads=1)
    batch = []
    for c in circs:
        c = c.copy()
        c.append(SaveProbabilities(len(measured)), [c.qubits[i] for i in measured])
        batch.append(c)
    res = sim.run(batch, shots=1).result()
    return [np.asarray(res.data(i)['probabilities'], float) for i in range(len(batch))]


def process(task):
    from qiskit_aer.noise import mixed_unitary_error
    t0 = time.time()
    dev, b = STATE['dev'], STATE['builder']
    inst = STATE['insts'][task['instance']]
    g, bt = task['gammas'], task['betas']
    isa = K.compile_noise_aware(K.qa.circuit(inst.model, g, bt, None, measure=True), dev)
    cp = K.compact(isa)
    ideal = K.ideal_probs_logical(inst, g, bt)
    assert 0.5 * np.abs(K.ideal_probs_compact(cp) - ideal).sum() < 1e-5
    n_cz = sum(1 for i in cp.circuit.data if i.operation.name == 'cz')
    rng = np.random.default_rng(SEED + task['index'])
    rows = []

    def row(variant, delta, p, background, **extra):
        m = K.quality_metrics(p, inst, ideal)
        rows.append(dict(instance=inst.name, problem=inst.problem, depth=task['depth'], n_cz=n_cz, delta=delta,
                         variant=variant, background=background, label='[SIM-R] synthetic coherent error', **m,
                         **extra))
    for delta in DELTAS:
        coh = with_errors(cp.circuit, delta)
        twirls = [with_errors(cp.circuit, delta, signs=rng.choice([-1, 1], size=(n_cz, 2))) for _ in range(K_TWIRL)]
        probs = sv_probs([coh] + twirls, cp.measured)
        row('coherent', delta, probs[0], 'none')
        tw = np.mean(probs[1:], axis=0)
        row('twirl_K32', delta, tw, 'none', twirl_instance_tv_mean=float(np.mean(
            [0.5 * np.abs(p - ideal).sum() for p in probs[1:]])))
        chan = mixed_unitary_error([(error_unitary(delta, sa, sb), 0.25) for sa in (1, -1) for sb in (1, -1)])
        exact_circ = with_errors(cp.circuit, delta, channel=chan.to_instruction())
        none_spec = K.NoiseSpec('exact_twirl_only', 'none', 'none', 'none', 'none', False)
        # density matrix with no gate noise model: run through Aer directly
        from qiskit_aer import AerSimulator
        from qiskit_aer.library import SaveProbabilities
        c2 = exact_circ.copy()
        c2.append(SaveProbabilities(len(cp.measured)), [c2.qubits[i] for i in cp.measured])
        pe = np.asarray(AerSimulator(method='density_matrix', max_parallel_threads=1).run(c2, shots=1)
                        .result().data()['probabilities'], float)
        row('twirl_exact', delta, pe, 'none')
        del none_spec
        if delta in BACKGROUND_DELTAS:
            for variant, circ in [('coherent', coh), ('twirl_exact', exact_circ)]:
                p = K.simulate(cp, BACKGROUND, b, circuit=circ)
                row(variant, delta, p, 'S5_gate_stochastic')
    p_bg = K.simulate(cp, BACKGROUND, b)
    row('no_coherent_error', 0.0, p_bg, 'S5_gate_stochastic')
    return task['key'], rows, time.time() - t0


def analyze(out):
    d = pd.read_csv(out / 'twirl_per_circuit.csv')
    tests = []
    for background in sorted(d.background.unique()):
        for delta in sorted(d[(d.background == background) & (d.delta > 0)].delta.unique()):
            g = d[(d.background == background) & (d.delta == delta)]
            w = g.pivot_table(index=['instance', 'depth'], columns='variant', values='tv_to_ideal').groupby(level=0).mean()
            for tw in ['twirl_K32', 'twirl_exact']:
                if tw not in w or 'coherent' not in w:
                    continue
                diff = (w[tw] - w['coherent']).to_numpy()
                r = K.wilcoxon_paired(diff)
                lo, hi = K.bootstrap_ci(diff)
                tests.append(dict(hypothesis='H11', background=background, delta=delta, metric='tv_to_ideal',
                                  comparison=f'{tw} - coherent', n=r['n'], mean_diff=r['mean'], ci95_low=lo,
                                  ci95_high=hi, twirl_lower=r['negative'], twirl_higher=r['positive'],
                                  wilcoxon_p=r['p'], rank_biserial=r['rank_biserial'], dz=r['dz'],
                                  label='[SIM-R] synthetic coherent error'))
    t = pd.DataFrame(tests)
    t['holm_p'] = np.nan
    for _, g in t.groupby(['background', 'comparison']):
        t.loc[g.index, 'holm_p'] = K.holm(g.wilcoxon_p.to_numpy())
    t.to_csv(out / 'twirl_tests.csv', index=False)
    # log-log slopes of TV versus delta per circuit (no background)
    slopes = []
    g0 = d[(d.background == 'none') & (d.delta > 0)]
    for (inst, depth, variant), h in g0.groupby(['instance', 'depth', 'variant']):
        h = h.sort_values('delta')
        small = h[h.delta <= 0.1]
        if (small.tv_to_ideal > 0).all() and len(small) >= 2:
            s = np.polyfit(np.log(small.delta), np.log(small.tv_to_ideal), 1)[0]
            slopes.append(dict(instance=inst, problem=h.problem.iloc[0], depth=depth, variant=variant,
                               loglog_slope_tv_delta_le_0p1=float(s), n_cz=int(h.n_cz.iloc[0])))
    s = pd.DataFrame(slopes)
    s.to_csv(out / 'twirl_loglog_slopes.csv', index=False)
    summ = d.groupby(['problem', 'background', 'delta', 'variant'])[['tv_to_ideal', 'p_quality5',
                                                                     'energy_quality']].mean().reset_index()
    summ.to_csv(out / 'twirl_summary.csv', index=False)
    print(t.round(5).to_string())
    print(s.groupby(['problem', 'variant']).loglog_slope_tv_delta_le_0p1.describe().round(3).to_string())
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--analyze-only', action='store_true')
    args = ap.parse_args()
    mode = 'smoke' if args.smoke else 'full'
    out = K.RESULTS / mode / 'twirling'
    out.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        analyze(out)
        return
    angles = K.load(K.RESULTS / mode / 'angles' / 'angles.json')
    depths = [1] if args.smoke else [1, 2, 3]
    rows = [r for r in angles['rows'] if r['scheme'] == 'opt' and r['depth'] in depths]
    tasks = [dict(key=f"{r['instance']}|{r['depth']}", instance=r['instance'], depth=r['depth'], index=i,
                  gammas=r['gammas'], betas=r['betas']) for i, r in enumerate(rows)]
    man = K.Manifest(__file__, vars(args), dict(twirl_rng_base=SEED, transpiler=[9700000, 9700001, 9700002]), out,
                     extra_inputs=['noise_mitigation/preregistration.json',
                                   f'noise_mitigation/results/{mode}/angles/angles.json'])
    man.data.update(deltas=DELTAS, background_deltas=BACKGROUND_DELTAS, k_twirl=K_TWIRL)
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
        for k, (key, rws, dt) in enumerate(pool.map(process, todo), 1):
            done[key] = rws
            with ck.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(key=key, rows=rws)) + '\n')
            print(f'[{k}/{len(todo)}] {key} {dt:.1f}s total {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame([r for rws in done.values() for r in rws]).to_csv(out / 'twirl_per_circuit.csv', index=False)
    t = analyze(out)
    man.finish(circuits=len(tasks), wall_s=time.time() - t0, tests=len(t))


if __name__ == '__main__':
    main()
