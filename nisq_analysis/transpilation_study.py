"""Offline comparison of compilation strategies for the 120 frozen round-1 QAOA circuits.

Nothing is submitted to IBM. Each strategy compiles the SAME frozen circuit (same
angles) for ibm_fez and is scored with the calibration snapshot S5 (the one saved at
round-1 submission):
  S0  fixed_prefix        the ISA circuits actually executed (qubits 0..n-1, opt. 3)
  S1  noise_aware         full device, preset opt. 3 (VF2 noise-aware layout + Sabre)
  S2  noise_aware_best8   S1 with 8 transpiler seeds, keep max estimated success (ESP)
  S3  swapnet_best_line   problem-aware QAOA swap network on the max-ESP line of n qubits
  S4  swapnet_prefix      same swap network on qubits 0..n-1 (isolates compilation from layout)
  S5  frac_swapnet_line   S3 with native fractional RZZ(theta) gates (Heron), angles folded to [0, pi/2]
  S6  frac_noise_aware    S1 with native fractional RZZ
Every compiled circuit must reproduce the ideal distribution without noise (TV < 1e-5; the
noiseless TV is stored per row. A first full run used 1e-6 and stopped at TV = 1.44e-6 on a
~150-gate circuit: floating-point accumulation, while a real non-equivalence gives TV >> 1e-3).
Resumable: finished circuits are appended to results/transpilation_checkpoint.jsonl.
Noisy evaluation: exact density-matrix probabilities with a noise model built from S5
(depolarizing + thermal relaxation per gate), then the asymmetric per-qubit readout
confusion of S5 applied analytically. Idle-time decoherence is not modeled.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import RZZGate
from qiskit.providers import BackendV2, Options
from qiskit.quantum_info import Statevector
from qiskit.transpiler import InstructionProperties, PassManager, generate_preset_pass_manager
from qiskit.transpiler.passes import Optimize1qGatesDecomposition
from qiskit_aer import AerSimulator
from qiskit_aer.library import SaveProbabilities
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeFez
from qiskit_ibm_runtime.transpiler.passes import FoldRzzAngle

import common as C

sys.path.insert(0, str(C.REPO / 'effectiveness_study'))
from hardware import H, bitprobs, ch, decode, feasibility_mask, load, qa  # noqa: E402

SNAP = 'S5'
SEED = 9600000
STRATEGIES = ['S0_fixed_prefix', 'S1_noise_aware', 'S2_noise_aware_best8', 'S3_swapnet_best_line',
              'S4_swapnet_prefix', 'S5_frac_swapnet_line', 'S6_frac_noise_aware']


class TargetBackend(BackendV2):
    def __init__(self, target):
        super().__init__(name='ibm_fez_snapshot')
        self._t = target

    @property
    def target(self):
        return self._t

    @property
    def max_circuits(self):
        return None

    @classmethod
    def _default_options(cls):
        return Options()

    def run(self, *args, **kwargs):
        raise NotImplementedError('offline analysis only')


def snapshot_targets(cal):
    fake = FakeFez()
    fake._props_dict = cal.props
    fake._target = None
    target = fake.target
    frac = deepcopy(target)
    props = {}
    for qargs, p in target['cz'].items():
        err = cal.rzz.get(tuple(sorted(qargs)))
        if err is not None and err < 0.5:
            props[qargs] = InstructionProperties(error=err, duration=p.duration)
    frac.add_instruction(RZZGate(Parameter('theta')), props)
    return target, frac


def zz_terms(m, gamma):
    """Per-layer single-qubit fields and ZZ angles exactly as in algorithms.circuit."""
    n = m.qubits
    field = np.array([-gamma * float(v) / m.scale for v in m.linear], float)
    pair = {}
    for (i, j), v in m.quadratic.items():
        field[i] += -gamma * v / (2 * m.scale)
        field[j] += -gamma * v / (2 * m.scale)
        key = (min(i, j), max(i, j))
        pair[key] = pair.get(key, 0.0) + gamma * v / (2 * m.scale)
    return field, {k: a for k, a in pair.items() if abs(a) > 1e-14}, n


def swap_network_circuit(m, gammas, betas, start=None, epsilon=0.1):
    """QAOA on a line with an odd-even swap network: every interacting pair meets once per layer.

    Returns the line circuit (logical i measured into clbit i) and, for each line edge,
    a CZ-equivalent count used to rank candidate physical lines.
    """
    n = m.qubits
    qc = QuantumCircuit(n, n)
    pos2log, log2pos = list(range(n)), list(range(n))
    cz_equiv = np.zeros(n - 1)
    theta = None
    if start is None:
        qc.h(range(n))
    else:
        theta = 2 * np.arcsin(np.sqrt(np.where(np.asarray(start) == 1, 1 - epsilon, epsilon)))
        for i, a in enumerate(theta):
            qc.ry(float(a), i)
    for gamma, beta in zip(gammas, betas):
        field, remaining, _ = zz_terms(m, float(gamma))
        for i, f in enumerate(field):
            if abs(f) > 1e-14:
                qc.rz(float(f), log2pos[i])
        layer = 0
        while remaining:
            if layer > n:
                raise AssertionError('swap network did not cover all pairs')
            for k in range(layer % 2, n - 1, 2):
                a, b = pos2log[k], pos2log[k + 1]
                key = (min(a, b), max(a, b))
                did_zz = key in remaining
                if did_zz:
                    qc.rzz(float(remaining.pop(key)), k, k + 1)
                if remaining:
                    qc.swap(k, k + 1)
                    pos2log[k], pos2log[k + 1] = b, a
                    log2pos[a], log2pos[b] = k + 1, k
                    cz_equiv[k] += 3
                elif did_zz:
                    cz_equiv[k] += 2
            layer += 1
        for i in range(n):
            q = log2pos[i]
            if theta is None:
                qc.rx(2 * float(beta), q)
            else:
                qc.ry(-float(theta[i]), q)
                qc.rz(2 * float(beta), q)
                qc.ry(float(theta[i]), q)
    qc.barrier()
    for i in range(n):
        qc.measure(log2pos[i], i)
    return qc, cz_equiv


def all_lines(edges_ok, n):
    adj = {}
    for a, b in edges_ok:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    paths = []

    def dfs(path):
        if len(path) == n:
            if path[0] < path[-1]:
                paths.append(tuple(path))
            return
        for nb in adj.get(path[-1], []):
            if nb not in path:
                dfs(path + [nb])
    for s in adj:
        dfs([s])
    return np.array(paths)


def ideal_probs(isa, phys):
    qc = isa.remove_final_measurements(inplace=False)
    active = sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits} | set(phys))
    small = QuantumCircuit(len(active))
    remap = {p: i for i, p in enumerate(active)}
    for inst in qc.data:
        if inst.operation.name == 'barrier':
            continue
        small.append(inst.operation, [remap[qc.find_bit(q).index] for q in inst.qubits])
    return Statevector(small).probabilities([remap[p] for p in phys])


def readout_forward(p, phys, cal):
    n = len(phys)
    t = p.reshape((2,) * n)
    for k, q in enumerate(phys):
        a = np.array([[1 - cal.p01[q], cal.p10[q]], [cal.p01[q], 1 - cal.p10[q]]])
        t = np.moveaxis(np.tensordot(a, t, axes=([1], [n - 1 - k])), 0, n - 1 - k)
    return t.reshape(-1)


def absorb_global_phase_gates(qc):
    """FoldRzzAngle may emit GlobalPhaseGate instructions, which Aer does not accept."""
    out = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name == 'global_phase':
            out.global_phase += inst.operation.params[0]
        else:
            out.append(inst)
    return out


def noisy_probs(isa, phys, noise, cal, sim):
    qc = absorb_global_phase_gates(isa.remove_final_measurements(inplace=False))
    qc.append(SaveProbabilities(len(phys)), [qc.qubits[p] for p in phys])
    p = np.asarray(sim.run(qc, noise_model=noise, shots=1).result().data()['probabilities'], float)
    return readout_forward(np.maximum(p, 0) / p.sum(), phys, cal)


def log_esp(isa, target, phys):
    total = 0.0
    for inst in isa.data:
        name = inst.operation.name
        if name in ('barrier', 'measure') or name not in target.operation_names:
            continue
        qargs = tuple(isa.find_bit(q).index for q in inst.qubits)
        props = target[name].get(qargs)
        if props is not None and props.error is not None:
            total += np.log1p(-min(props.error, 0.999999))
    for q in phys:
        total += np.log1p(-target['measure'][(q,)].error)
    return float(total)


def two_qubit_stats(isa):
    names = [inst.operation.name for inst in isa.data if len(inst.qubits) == 2 and inst.operation.name != 'barrier']
    return dict(cz=names.count('cz'), rzz=names.count('rzz'), two_qubit=len(names),
                circuit_depth=isa.depth(lambda x: x.operation.name != 'barrier'),
                depth_2q=isa.depth(lambda x: len(x.qubits) == 2 and x.operation.name != 'barrier'))


def fold_fractional(isa, frac_target):
    out = PassManager([FoldRzzAngle(), Optimize1qGatesDecomposition(target=frac_target)]).run(isa)
    for inst in out.data:
        if inst.operation.name == 'rzz':
            th = float(inst.operation.params[0])
            assert -1e-9 <= th <= np.pi / 2 + 1e-9, f'RZZ angle {th} outside [0, pi/2]'
    return out


STATE = {}
CHECKPOINT = C.OUT / 'transpilation_checkpoint.jsonl'


def setup():
    cal = C.load_snapshot(SNAP)
    target, frac = snapshot_targets(cal)
    ok_edges = [e for e, v in cal.cz.items() if v < 0.5]
    lines = {n: all_lines(ok_edges, n) for n in (6, 8)}
    line_logs = {}
    for n, P in lines.items():
        cz_log = np.array([[np.log1p(-cal.cz[tuple(sorted((p[k], p[k + 1])))]) for k in range(n - 1)] for p in P])
        ro_log = np.log1p(-cal.readout[P]).sum(axis=1)
        line_logs[n] = (cz_log, ro_log)
    ibm = pd.read_csv(C.REPO / 'effectiveness_study/results/ibm_analysis_2026_11_09/per_circuit_comparison.csv')
    STATE.update(cal=cal, target=target, frac=frac, lines=lines, line_logs=line_logs,
                 noise=NoiseModel.from_backend(TargetBackend(target)),
                 noise_frac=NoiseModel.from_backend(TargetBackend(frac)),
                 sim=AerSimulator(method='density_matrix', max_parallel_threads=1),
                 plan=load(H / 'plan.json'), order=load(H / 'round1/order.json'),
                 executed=C.load_campaign_circuits('expanded_round1'),
                 ibm=ibm[(ibm.source == 'IBM') & (ibm.refinement == 'raw')].set_index(['instance', 'ansatz', 'depth']))


def process(pub):
    t0 = time.time()
    S = STATE
    cal, target, frac, lines, line_logs = S['cal'], S['target'], S['frac'], S['lines'], S['line_logs']
    r = S['plan'][S['order'][pub]]
    m = decode(r)
    n = m.qubits
    e = ch.all_energies(m)
    valid = feasibility_mask(r['payload']) if r['problem'] == 'offloading' else np.ones(len(e), bool)
    reference = float(e[valid].min())
    refine = ch.local_refinement_map(e, n)
    ideal = np.abs(qa.state(m, r['gammas'], r['betas'], energies=e, start=r['start'])) ** 2
    logical = qa.circuit(m, r['gammas'], r['betas'], r['start'], measure=True)
    line_qc, cz_equiv = swap_network_circuit(m, r['gammas'], r['betas'], r['start'])
    assert 0.5 * np.abs(ideal_probs(logical, C.measured_physical_qubits(logical)) - ideal).sum() < 1e-9, 'bit order'
    assert 0.5 * np.abs(ideal_probs(line_qc, C.measured_physical_qubits(line_qc)) - ideal).sum() < 1e-9, \
        'swap network not equivalent'
    cz_log, ro_log = line_logs[n]
    best_line = [int(q) for q in lines[n][int(np.argmax(cz_log @ cz_equiv + ro_log))]]

    compiled, ctime = {'S0_fixed_prefix': S['executed'][pub]}, {'S0_fixed_prefix': float('nan')}
    pm = lambda t, seed=SEED, layout=None: generate_preset_pass_manager(
        target=t, optimization_level=3, seed_transpiler=seed, initial_layout=layout)

    def timed(name, fn):
        t = time.time()
        compiled[name] = fn()
        ctime[name] = time.time() - t
    timed('S1_noise_aware', lambda: pm(target).run(logical))
    timed('S2_noise_aware_best8', lambda: max([pm(target, seed=SEED + s).run(logical) for s in range(8)],
                                              key=lambda c: log_esp(c, target, C.measured_physical_qubits(c))))
    timed('S3_swapnet_best_line', lambda: pm(target, layout=best_line).run(line_qc))
    timed('S4_swapnet_prefix', lambda: pm(target, layout=list(range(n))).run(line_qc))
    timed('S5_frac_swapnet_line', lambda: fold_fractional(pm(frac, layout=best_line).run(line_qc), frac))
    timed('S6_frac_noise_aware', lambda: fold_fractional(pm(frac).run(logical), frac))

    key = (r['instance'], r['ansatz'], r['depth'])
    rows = []
    for name in STRATEGIES:
        isa = compiled[name]
        phys = C.measured_physical_qubits(isa)
        tv_ideal_noiseless = 0.5 * np.abs(ideal_probs(isa, phys) - ideal).sum()
        assert tv_ideal_noiseless < 1e-5, f'{name} not equivalent for {r["id"]}: TV {tv_ideal_noiseless}'
        is_frac = name.startswith('S5') or name.startswith('S6')
        t_eval = frac if is_frac else target
        p = noisy_probs(isa, phys, S['noise_frac'] if is_frac else S['noise'], cal, S['sim'])
        row = dict(pub=pub, id=r['id'], instance=r['instance'], problem=r['problem'], ansatz=r['ansatz'],
                   depth=r['depth'], qubits=n, strategy=name, measured_physical=' '.join(map(str, phys)),
                   active_qubits=len({isa.find_bit(q).index for inst in isa.data for q in inst.qubits}),
                   log_esp=log_esp(isa, t_eval, phys), compile_seconds=ctime[name],
                   tv_noiseless_check=float(tv_ideal_noiseless), **two_qubit_stats(isa))
        for label, idx in [('raw', np.arange(len(e))), ('local', refine)]:
            good = valid[idx] & (e[idx] <= reference * 1.05 + 1e-7)
            row[f'sim_p_quality5_{label}'] = float(p[good].sum())
            row[f'sim_p_feasible_{label}'] = float(p[valid[idx]].sum())
        row['sim_tv_to_ideal'] = float(0.5 * np.abs(p - ideal).sum())
        row['ideal_p_quality5_raw'] = float(ideal[valid & (e <= reference * 1.05 + 1e-7)].sum())
        if name == 'S0_fixed_prefix':
            row['ibm_p_quality5_raw'] = float(S['ibm'].loc[key, 'p_quality5'])
            counts, _ = bitprobs(load(H / f'round1/counts_{pub:03d}.json'), n)
            row['tv_sim_vs_ibm'] = float(0.5 * np.abs(p - counts).sum())
        rows.append(row)
    summary = {s[:2]: two_qubit_stats(compiled[s])['two_qubit'] for s in STRATEGIES}
    return pub, rows, f'{r["id"]} 2q: {summary} {time.time() - t0:.0f}s'


def main():
    started = time.time()
    C.OUT.mkdir(exist_ok=True)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] not in ('', 'all') else None
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    plan, order = load(H / 'plan.json'), load(H / 'round1/order.json')
    picks = [i for i in range(len(order)) if plan[order[i]]['depth'] > 0][:limit] if limit else list(range(len(order)))
    done = {}
    if limit is None and CHECKPOINT.exists():
        for line in CHECKPOINT.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            done[item['pub']] = item['rows']
    todo = [p for p in picks if p not in done]
    print(f'{len(done)} circuits from checkpoint, {len(todo)} to run with {workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=setup) as pool:
        for k, (pub, rows, msg) in enumerate(pool.map(process, todo), 1):
            done[pub] = rows
            if limit is None:
                with CHECKPOINT.open('a', encoding='utf-8') as f:
                    f.write(json.dumps({'pub': pub, 'rows': rows}) + '\n')
            print(f'[{k}/{len(todo)}] {pub + 1}/120 {msg} total {time.time() - started:.0f}s', flush=True)
    d = pd.DataFrame([row for pub in sorted(done) for row in done[pub]])
    d.to_csv(C.OUT / ('transpilation_per_circuit.csv' if limit is None else 'transpilation_smoke.csv'), index=False)
    print('done', f'{time.time() - started:.0f}s')


if __name__ == '__main__':
    main()
