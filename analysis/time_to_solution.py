"""End-to-end time-to-solution decomposition for classical and hybrid pipelines (T05/T08, track TA4).

Components and their provenance (every row carries a type label):
  [HW]      queue (running - created), execution wall (finished - running) and QPU seconds
            (usage.quantum_seconds) of the 7 frozen ibm_fez jobs, read from their
            runtime_metrics.json files (cited per row). No IBM contact.
  [CLÁSS]   classical solve times measured on this machine by classical_benchmark
            (offloading/references.csv, global_methods.csv; channels/*_methods.csv).
  [COMP]    transpilation times measured here (optimization_level 3, FakeFez properties, a
            target WITHOUT the S5-inoperable elements: qubits 72/148 and coupler 32-33; every
            compiled circuit is checked not to touch them) and the existing v2 records of
            nisq_analysis (S1/S2/S6 and R2 are not affected by the F1 label bug).
  [SIM-ID]  training times of the frozen hardware plan (statevector, exhaustive energies:
            CIRCULAR training, kept only as a lower bound of classical-side cost) and dense
            statevector simulation times measured here.
  [PROJ]    projections: QPU time of a shot-based training loop = evaluations x per-circuit QPU
            time measured in the expanded round 1.
  [HIP]     offloading slot length (the SBRC offloading model has no physical slot duration).
Decision windows: channels 2 s per window (effectiveness_study/channels.py, step 2 s; the static
campaign's "smooth" snapshot is also 2 s). Offloading: parametric slot length {0.1, 1, 10, 60} s [HIP].

Usage: python analysis/time_to_solution.py [--bench-mode full|smoke] [--out DIR] [--repeats 5]
"""
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / 'classical_benchmark', REPO / 'effectiveness_study', REPO / 'uav_channel_reconfiguration',
           REPO / 'complexity_study', REPO / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd

import cb_common as C

INOPERABLE_QUBITS = {72, 148}
INOPERABLE_EDGES = {(32, 33)}
CHANNEL_WINDOW_S = 2.0
OFFLOADING_SLOT_S = [0.1, 1.0, 10.0, 60.0]

HW_JOBS = [
    dict(campaign='pilot (offloading surrogate)', folder='ibm_quantum/runs/pilot', counts='counts_*.json',
         ownership='circuits from the IJNM compact surrogate; ONLY timing metadata is used'),
    dict(campaign='replication R1 basic', folder='ibm_quantum/runs/replication_coupled/round1_basic', counts='counts_*.json',
         ownership='mixed job: 12 surrogate + 9 SBRC coupled_v2 circuits; ONLY timing metadata is used'),
    dict(campaign='replication R1 suppressed', folder='ibm_quantum/runs/replication_coupled/round1_suppressed', counts='counts_*.json',
         ownership='mixed job (as above); ONLY timing metadata is used'),
    dict(campaign='replication R2 suppressed', folder='ibm_quantum/runs/replication_coupled/round2_suppressed', counts='counts_*.json',
         ownership='mixed job (as above); ONLY timing metadata is used'),
    dict(campaign='replication R2 basic', folder='ibm_quantum/runs/replication_coupled/round2_basic', counts='counts_*.json',
         ownership='mixed job (as above); ONLY timing metadata is used'),
    dict(campaign='channels pilot4', folder='uav_channel_reconfiguration/results/ibm_pilot4', counts='counts_?.json',
         ownership='SBRC'),
    dict(campaign='expanded round 1', folder='effectiveness_study/results/hardware/round1', counts='counts_*.json',
         ownership='SBRC'),
]


def _ts(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00'))


def hardware_jobs():
    rows = []
    for j in HW_JOBS:
        folder = REPO / j['folder']
        rm = C.load_json(folder / 'runtime_metrics.json')
        ts = rm['timestamps']
        files = sorted(folder.glob(j['counts']))
        shots = [sum(C.load_json(f).values()) for f in files]
        created, running, finished = _ts(ts['created']), _ts(ts['running']), _ts(ts['finished'])
        qpu = float(rm['usage']['quantum_seconds'])
        rows.append(dict(campaign=j['campaign'], ownership=j['ownership'], source=str(Path(j['folder']) / 'runtime_metrics.json'),
                         created_utc=ts['created'], running_utc=ts['running'], finished_utc=ts['finished'],
                         queue_s=(running - created).total_seconds(), execution_wall_s=(finished - running).total_seconds(),
                         qpu_s=qpu, circuits=len(files), shots_total=int(sum(shots)),
                         shots_per_circuit=int(np.median(shots)) if shots else None,
                         qpu_s_per_circuit=qpu / len(files) if files else None,
                         qpu_ms_per_shot=1000 * qpu / sum(shots) if shots else None, label='[HW]'))
    return rows


# --------------------------------------------------------------------------------------
def safe_target():
    """FakeFez target restricted to the largest connected component after removing the
    S5-inoperable qubits/coupler. Returns (target, physical list)."""
    from qiskit.transpiler import Target
    from qiskit_ibm_runtime.fake_provider import FakeFez
    src = FakeFez().target
    edges = {tuple(sorted(q)) for q in src['cz'] if q is not None}
    edges = {e for e in edges if not (set(e) & INOPERABLE_QUBITS) and e not in INOPERABLE_EDGES}
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen, comps = set(), []
    for s in adj:
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u] - seen:
                seen.add(v)
                stack.append(v)
        comps.append(sorted(comp))
    phys = max(comps, key=len)
    idx = {p: i for i, p in enumerate(phys)}
    target = Target(num_qubits=len(phys), dt=src.dt, qubit_properties=[src.qubit_properties[p] for p in phys])
    for name in ['rz', 'sx', 'x', 'id', 'measure', 'reset', 'cz']:
        if name not in src.operation_names:
            continue
        props = {}
        for q, p in src[name].items():
            if q is None or not all(x in idx for x in q):
                continue
            if len(q) == 2 and tuple(sorted(q)) not in edges:
                continue
            props[tuple(idx[x] for x in q)] = p
        target.add_instruction(src.operation_from_name(name), props, name=name)
    return target, phys


def check_isa(isa, phys):
    used = set()
    for inst in isa.data:
        qs = [phys[isa.find_bit(q).index] for q in inst.qubits]
        if inst.operation.name in ('barrier',):
            continue
        if any(q in INOPERABLE_QUBITS for q in qs):
            return False, 'uses inoperable qubit'
        if len(qs) == 2 and tuple(sorted(qs)) in INOPERABLE_EDGES:
            return False, 'uses inoperable coupler'
        used.update(qs)
    return True, f'{len(used)} physical qubits'


def measured_components(repeats):
    """Local measurements of generation, QUBO build, simulation, transpilation and post-processing."""
    import campaign as camp
    import model as ch
    import algorithms as qa
    import models as off
    from qiskit.transpiler import generate_preset_pass_manager
    rows = []

    def timeit(fn, k=repeats):
        vals = []
        for _ in range(k):
            t = time.perf_counter()
            res = fn()
            vals.append(time.perf_counter() - t)
        return float(np.median(vals)), res

    # generation and build
    s, (payload, ctx) = timeit(lambda: off.coupled_instance(8, 9600800))
    rows.append(dict(pipeline='offloading 8-task (hardware size)', component='problem generation + 2-alternative QUBO build',
                     seconds=s, label='[CLÁSS]', source='complexity_study/models.py::coupled_instance (measured here)'))
    for n in (16, 32):
        s, _ = timeit(lambda: off.coupled_instance(n, 9100000 + 100 * n))
        rows.append(dict(pipeline=f'offloading {n}-task (integration)', component='problem generation + QUBO build',
                         seconds=s, label='[CLÁSS]', source='complexity_study/models.py::coupled_instance (measured here)'))
    s, _ = timeit(lambda: camp.restrict(payload, np.zeros(8, int), list(range(8))))
    rows.append(dict(pipeline='offloading block', component='block QUBO conditioning (restrict)', seconds=s, label='[CLÁSS]',
                     source='effectiveness_study/campaign.py::restrict (measured here)'))
    data = ch.scenario('crossing', 8, 9203000)
    s, m8 = timeit(lambda: ch.build_model(data, 1, np.arange(8) % 2))
    rows.append(dict(pipeline='channels 8-link window', component='channel QUBO build (build_model)', seconds=s, label='[CLÁSS]',
                     source='uav_channel_reconfiguration/model.py::build_model (measured here)'))
    s, _ = timeit(lambda: ch.bits_table(8)[int(np.argmin(ch.all_energies(m8)))])
    rows.append(dict(pipeline='channels 8-link window', component='exact enumeration (256 states)', seconds=s, label='[CLÁSS]',
                     source='measured here'))
    # simulation (dense statevector, p = 2)
    qm = camp.payload_model(payload)
    e = ch.all_energies(qm)
    s, _ = timeit(lambda: np.abs(qa.state(qm, [.3, .5], [.4, .2], energies=e)) ** 2)
    rows.append(dict(pipeline='offloading 8-task (hardware size)', component='ideal statevector simulation p=2', seconds=s,
                     label='[SIM-ID]', source='uav_channel_reconfiguration/algorithms.py::state (measured here)'))
    # post-processing on a real frozen counts file (decode + local refinement map + feasibility of the best)
    counts = C.load_json(REPO / 'effectiveness_study/results/hardware/round1/counts_000.json')

    def post():
        p, _ = camp.bitprobs(counts, 8)
        ref = ch.local_refinement_map(e, 8)
        cand = np.unique(ref[np.flatnonzero(p)])
        valid = [camp.feasibility_mask_for_bits(payload, ch.bits_table(8)[c], ctx) for c in cand]
        return cand, valid
    s, _ = timeit(post)
    rows.append(dict(pipeline='hybrid (any 8-qubit circuit)', component='post-processing: decode 1024 shots + refinement + feasibility',
                     seconds=s, label='[CLÁSS]', source='effectiveness_study/results/hardware/round1/counts_000.json (read-only), measured here'))
    # transpilation on a safe target
    target, phys = safe_target()
    circuits = [('offloading 8-qubit standard p=1', qa.circuit(qm, [.3], [.4], measure=True)),
                ('offloading 8-qubit standard p=2', qa.circuit(qm, [.3, .5], [.4, .2], measure=True)),
                ('channels 8-link standard p=1', qa.circuit(m8, [.3], [.4], measure=True)),
                ('channels 8-link standard p=2', qa.circuit(m8, [.3, .5], [.4, .2], measure=True))]
    m16 = ch.build_model(ch.scenario('spread', 16, 9301600), 1, np.arange(16) % 2)
    circuits.append(('channels 16-link standard p=1', qa.circuit(m16, [.3], [.4], measure=True)))
    for label, qc in circuits:
        vals = []
        ok_all = True
        msg = ''
        for k in range(max(2, repeats // 2)):
            pm = generate_preset_pass_manager(optimization_level=3, target=target, seed_transpiler=9700000 + k)
            t = time.perf_counter()
            isa = pm.run(qc)
            vals.append(time.perf_counter() - t)
            ok, msg = check_isa(isa, phys)
            ok_all &= ok
        rows.append(dict(pipeline=label, component='transpilation O3 (safe ibm_fez subtarget, FakeFez props)',
                         seconds=float(np.median(vals)), seconds_max=float(np.max(vals)), label='[COMP]',
                         valid_no_inoperable=ok_all, note=msg, source='measured here (qiskit generate_preset_pass_manager)'))
    return rows


def existing_records():
    rows = []
    plan = pd.read_json(REPO / 'effectiveness_study/results/hardware/plan.json')
    plan['training_s'] = plan.training_s.astype(float)
    plan['training_evaluations'] = plan.training_evaluations.astype(float)
    for (prob, depth), g in plan[plan.depth.astype(int) > 0].groupby(['problem', 'depth']):
        rows.append(dict(pipeline=f'{prob} hardware circuit p={depth}', component='training (statevector, exhaustive energies; CIRCULAR)',
                         seconds=float(g.training_s.median()), seconds_max=float(g.training_s.max()),
                         evaluations=float(g.training_evaluations.median()), label='[SIM-ID]',
                         source='effectiveness_study/results/hardware/plan.json (training_s, training_evaluations)'))
    tr = pd.read_csv(REPO / 'effectiveness_study/results/offloading_integration/traces.csv')
    q = tr[tr.training_s > 0]
    rows.append(dict(pipeline='offloading integration block (8 bits, p=2)', component='training (statevector, exhaustive energies; CIRCULAR)',
                     seconds=float(q.training_s.median()), seconds_max=float(q.training_s.max()),
                     evaluations=float(q.training_evaluations.median()), label='[SIM-ID]',
                     source='effectiveness_study/results/offloading_integration/traces.csv'))
    tp = pd.read_csv(REPO / 'nisq_analysis/results/transpilation_per_circuit.csv')
    for strat in ['S1_noise_aware', 'S2_noise_aware_best8', 'S6_frac_noise_aware']:
        g = tp[tp.strategy == strat].compile_seconds.dropna()
        rows.append(dict(pipeline='120 hardware circuits (6-8 qubits)', component=f'transpilation {strat} (v2 record)',
                         seconds=float(g.median()), seconds_max=float(g.max()), label='[COMP]',
                         source='nisq_analysis/results/transpilation_per_circuit.csv (v2; S1/S2/S6 unaffected by F1)'))
    rs = pd.read_csv(REPO / 'nisq_analysis/results/resource_scaling.csv')
    for links, g in rs[rs.strategy == 'R2_noise_aware'].groupby('links'):
        rows.append(dict(pipeline=f'channels {links}-link', component='transpilation R2_noise_aware (v2 record)',
                         seconds=float(g.compile_s.median()), seconds_max=float(g.compile_s.max()), label='[COMP]',
                         source='nisq_analysis/results/resource_scaling.csv (v2)'))
    return rows


def benchmark_records(bench_dir):
    rows = []
    off_dir = bench_dir / 'offloading'
    if (off_dir / 'references.csv').exists():
        ref = pd.read_csv(off_dir / 'references.csv')
        for n, g in ref.groupby('tasks'):
            rows.append(dict(pipeline=f'offloading {n}-task complete model', component='full MILP (HiGHS) solve incl. build',
                             seconds=float(g.milp_runtime_s.median()), seconds_max=float(g.milp_runtime_s.max()),
                             label='[CLÁSS]', source=str((off_dir / 'references.csv').relative_to(REPO))))
        gm = pd.read_csv(off_dir / 'global_methods.csv')
        for (n, meth), g in gm.groupby(['tasks', 'method']):
            rows.append(dict(pipeline=f'offloading {n}-task complete model', component=f'{meth}',
                             seconds=float(g.runtime_s.median()), seconds_max=float(g.runtime_s.max()), label='[CLÁSS]',
                             source=str((off_dir / 'global_methods.csv').relative_to(REPO))))
    ch_dir = bench_dir / 'channels'
    for name in ['scale84_methods.csv', 'temporal_methods.csv']:
        f = ch_dir / name
        if not f.exists():
            continue
        d = pd.read_csv(f)
        for (n, meth), g in d.groupby(['links', 'method']):
            rows.append(dict(pipeline=f'channels {n}-link window ({name.split("_")[0]})', component=meth,
                             seconds=float(g.runtime_s.median()), seconds_max=float(g.runtime_s.max()), label='[CLÁSS]',
                             within_2s_window_fraction=float((g.runtime_s <= CHANNEL_WINDOW_S).mean()),
                             source=str(f.relative_to(REPO))))
    return rows


def pipelines(hw, comps):
    """End-to-end compositions versus the decision windows."""
    hw = pd.DataFrame(hw)
    c = pd.DataFrame(comps)

    def get(pipe, comp_prefix, col='seconds'):
        sub = c[(c.pipeline == pipe) & (c.component.str.startswith(comp_prefix))]
        return float(sub[col].iloc[0]) if len(sub) else float('nan')

    sbrc = hw[hw.ownership == 'SBRC']
    expanded = hw[hw.campaign == 'expanded round 1'].iloc[0]
    per_circuit_qpu = expanded.qpu_s / expanded.circuits
    queue_all = hw.queue_s.values
    rows = []
    gen8 = get('offloading 8-task (hardware size)', 'problem generation')
    post = get('hybrid (any 8-qubit circuit)', 'post-processing')
    tr = get('offloading 8-qubit standard p=2', 'transpilation O3')
    train = get('offloading hardware circuit p=2', 'training')
    train_evals = get('offloading hardware circuit p=2', 'training', 'evaluations')
    for qname, q in [('queue min (HW)', float(np.min(queue_all))), ('queue median (HW)', float(np.median(queue_all))),
                     ('queue max (HW)', float(np.max(queue_all))), ('queue 0 (dedicated access, hypothetical)', 0.0)]:
        exec_min = float(hw.execution_wall_s.min())
        total = gen8 + train + tr + q + exec_min + post
        rows.append(dict(pipeline='hybrid IBM, offloading 8-qubit block, frozen angles', scenario=qname,
                         generation_s=gen8, training_s=train, transpile_s=tr, queue_s=q,
                         execution_wall_s=exec_min, post_s=post, total_s=total,
                         label='[HW] queue/execution + [SIM-ID] training + [COMP] transpile + [CLÁSS] post',
                         ratio_to_channel_window=total / CHANNEL_WINDOW_S,
                         **{f'ratio_to_offloading_slot_{s}s': total / s for s in OFFLOADING_SLOT_S}))
    # shot-based (non-circular) training projection: one circuit evaluation per optimizer step
    proj = train_evals * per_circuit_qpu
    rows.append(dict(pipeline='hybrid IBM, shot-based training on QPU (projection)', scenario='session, no queue between evaluations',
                     training_s=proj, total_s=proj + tr + post, label='[PROJ] evaluations x measured QPU s/circuit',
                     note=f'{train_evals:.0f} evaluations x {per_circuit_qpu:.3f} s (expanded round 1: {expanded.qpu_s:.0f} s / {int(expanded.circuits)} circuits at 1024 shots)',
                     ratio_to_channel_window=(proj + tr + post) / CHANNEL_WINDOW_S))
    m_exact = get('channels 8-link window', 'exact enumeration')
    b8 = get('channels 8-link window', 'channel QUBO build')
    rows.append(dict(pipeline='classical, channels 8-link exact enumeration', scenario='local CPU', generation_s=b8,
                     total_s=b8 + m_exact, label='[CLÁSS]', ratio_to_channel_window=(b8 + m_exact) / CHANNEL_WINDOW_S))
    for n in (16, 32):
        sub = c[(c.pipeline == f'offloading {n}-task complete model') & (c.component == 'full MILP (HiGHS) solve incl. build')]
        if len(sub):
            g = get(f'offloading {n}-task (integration)', 'problem generation')
            t = float(sub.seconds_max.iloc[0])
            rows.append(dict(pipeline=f'classical, offloading {n}-task full MILP (worst case)', scenario='local CPU',
                             generation_s=g, total_s=g + t, label='[CLÁSS]',
                             **{f'ratio_to_offloading_slot_{s}s': (g + t) / s for s in OFFLOADING_SLOT_S}))
    rows.append(dict(pipeline='IBM job without queue (smallest measured job)', scenario='pilot4: 2 circuits x 2048 shots',
                     execution_wall_s=float(sbrc[sbrc.campaign == 'channels pilot4'].execution_wall_s.iloc[0]),
                     qpu_s=float(sbrc[sbrc.campaign == 'channels pilot4'].qpu_s.iloc[0]),
                     total_s=float(sbrc[sbrc.campaign == 'channels pilot4'].execution_wall_s.iloc[0]), label='[HW]',
                     ratio_to_channel_window=float(sbrc[sbrc.campaign == 'channels pilot4'].execution_wall_s.iloc[0]) / CHANNEL_WINDOW_S))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bench-mode', default='full', choices=['full', 'smoke'])
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--repeats', type=int, default=5)
    args = ap.parse_args()
    out = args.out or (C.RESULTS / args.bench_mode / 'time_to_solution')
    started = C.now()
    hw = hardware_jobs()
    comps = measured_components(args.repeats) + existing_records() + benchmark_records(C.RESULTS / args.bench_mode)
    pipes = pipelines(hw, comps)
    C.write_csv(out / 'hardware_jobs.csv', hw)
    C.write_csv(out / 'components.csv', comps)
    C.write_csv(out / 'pipelines.csv', pipes)
    q = np.array([r['queue_s'] for r in hw])
    summary = dict(channel_window_s=CHANNEL_WINDOW_S, offloading_slot_s_hypotheses=OFFLOADING_SLOT_S,
                   queue_h_min=float(q.min() / 3600), queue_h_median=float(np.median(q) / 3600), queue_h_max=float(q.max() / 3600),
                   qpu_s_total=float(sum(r['qpu_s'] for r in hw)), jobs=len(hw),
                   execution_wall_s_min=float(min(r['execution_wall_s'] for r in hw)),
                   any_hw_job_within_channel_window=bool(any(r['queue_s'] + r['execution_wall_s'] <= CHANNEL_WINDOW_S for r in hw)),
                   transpile_checks_all_valid=bool(all(r.get('valid_no_inoperable', True) for r in comps)))
    C.save_json(out / 'summary.json', summary)
    C.write_manifest(out, script='analysis/time_to_solution.py', args={k: str(v) for k, v in vars(args).items()},
                     seeds={'transpiler': '9700000 + k'}, started_utc=started, ended_utc=C.now(),
                     extra={'status': 'complete'})
    print(summary)


if __name__ == '__main__':
    sys.exit(main())
