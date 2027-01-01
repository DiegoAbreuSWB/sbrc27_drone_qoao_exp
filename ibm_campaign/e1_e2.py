"""IBM campaigns E1 (frozen R2 of the expanded campaign) and E2 (multi-day C3 / DD / twirling / REM).

PREPARED, NOT EXECUTED. Nothing here has been submitted. Default commands are offline: they build the PUB plan,
check operability against an offline calibration snapshot and estimate QPU time. Submission needs:
  * credentials from a saved Qiskit account or the environment variable IBM_QUANTUM_API_KEY (optional
    IBM_QUANTUM_INSTANCE). This script never reads key files and never prints credentials;
  * the flag --approved-qpu-seconds X with X >= the estimate printed by the plan command (explicit authorisation);
  * no previous job.json in the round folder (no silent resubmission).

Commands
  plan-e1                       offline: E1 plan (R1 ISA circuits, new order rng 9600002), budget, hashes
  submit-e1 --approved-qpu-seconds X
  plan-e2 --day D               offline: E2 day plan (arms S0 / S_RT / S_CA, DD/twirling factorial, REM circuits)
  submit-e2 --day D --approved-qpu-seconds X [--reduced]
  collect --round e1|e2_dayD    download results, properties(datetime=execution start), metrics, job.inputs

QPU budget base: 0.2917 s per 1024-shot circuit (R1: 35 s / 120 circuits, effectiveness_study/results/hardware/
round1/runtime_metrics.json); twirled circuits x1.154 (R1 suppressed/basic). DD overhead not measured (x1.0).
"""
import os

# Reproducible compilation: Qiskit's multi-threaded Rust passes broke layout ties differently between processes
# for the same seed_transpiler (nisq_analysis/REPORT_v3.md, section 5). Must be set before qiskit is imported.
os.environ.setdefault('RAYON_NUM_THREADS', '1')

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / 'effectiveness_study' / 'results' / 'hardware'
OUT = ROOT / 'ibm_campaign' / 'runs'
BASE_S_PER_CIRCUIT = 35.0 / 120
TWIRL_FACTOR = 15.0 / 13.0
SHOTS = 1024
REM_SHOTS = 4096
BACKEND = 'ibm_fez'
sys.path.insert(0, str(ROOT / 'effectiveness_study'))
sys.path.insert(0, str(ROOT / 'nisq_analysis'))


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str), encoding='utf-8')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def r1_circuits_by_plan_index():
    """R1 ISA circuits keyed by plan index (R1 stored them in its own submission order)."""
    from qiskit import qpy
    with (H / 'round1' / 'circuits.qpy').open('rb') as f:
        circuits = qpy.load(f)
    order = load(H / 'round1' / 'order.json')
    assert len(circuits) == len(order) == 120
    return {int(i): c for i, c in zip(order, circuits)}


def operability(circuits, target):
    """Operations that a target does not support (dead qubit/coupler or missing gate). 0 means submittable as is."""
    bad = []
    for k, isa in enumerate(circuits):
        for inst in isa.data:
            name = inst.operation.name
            if name in ('barrier', 'measure', 'delay'):
                continue
            q = tuple(isa.find_bit(x).index for x in inst.qubits)
            ok = name in target.operation_names and target[name].get(q) is not None
            if ok and target[name][q] is not None and (target[name][q].error or 0) >= 0.5:
                ok = False
            if not ok:
                bad.append((k, name, q))
    return bad


def offline_target(snapshot):
    import swapnet as SN
    tg, _, _, _ = SN.build_targets(snapshot)
    return tg


def service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    token = os.environ.get('IBM_QUANTUM_API_KEY')
    inst = os.environ.get('IBM_QUANTUM_INSTANCE') or None
    if token:
        return QiskitRuntimeService(channel='ibm_quantum_platform', token=token, instance=inst)
    return QiskitRuntimeService()  # saved account; raises if none


def require_approval(estimate, approved):
    if approved is None or approved < estimate:
        raise SystemExit(f'Refusing to submit: estimate {estimate:.1f} s of QPU exceeds the approved budget '
                         f'({approved}). Pass --approved-qpu-seconds only after the user authorises it.')


# ------------------------------------------------------------------------------------------------- E1
def plan_e1(snapshot='S5'):
    byidx = r1_circuits_by_plan_index()
    order = np.random.default_rng(9600002).permutation(120).tolist()
    circuits = [byidx[i] for i in order]
    bad = operability(circuits, offline_target(snapshot))
    est = len(circuits) * BASE_S_PER_CIRCUIT
    plan = dict(campaign='E1', created_utc=now(), backend=BACKEND, circuits=len(circuits), shots=SHOTS,
                order_seed=9600002, order=order, offline_snapshot=snapshot,
                inoperable_ops_offline=len(bad), inoperable_examples=bad[:10],
                qpu_estimate_s=round(est, 1), qpu_estimate_with_margin_s=[round(est * 1.3, 1), round(est * 1.5, 1)],
                options=dict(dynamical_decoupling=False, twirling=False),
                script_sha256=sha(__file__), r1_circuits_sha256=sha(H / 'round1' / 'circuits.qpy'),
                note='Same ISA circuits as R1. If the day target reports an inoperable element, submit-e1 recompiles '
                     'with the R1 policy (prefix layout, opt 3, seed 9600000) and records the difference.')
    save(OUT / 'e1' / 'plan_e1.json', plan)
    print(f'E1: {len(circuits)} circuits, {len(bad)} inoperable ops under {snapshot}, QPU ~{est:.1f} s '
          f'({est * 1.3:.0f}-{est * 1.5:.0f} s with margin)')
    return plan


def submit_e1(approved):
    folder = OUT / 'e1'
    if (folder / 'job.json').exists() or (folder / 'submission_started.json').exists():
        raise SystemExit('E1 already submitted (or ambiguous prior attempt): inspect IBM before repeating.')
    plan = plan_e1()
    require_approval(plan['qpu_estimate_s'], approved)
    from qiskit_ibm_runtime import SamplerV2
    svc = service()
    backend = svc.backend(BACKEND, use_fractional_gates=False)
    byidx = r1_circuits_by_plan_index()
    circuits = [byidx[i] for i in plan['order']]
    bad = operability(circuits, backend.target)
    recompiled = []
    if bad:
        from qiskit.transpiler import generate_preset_pass_manager
        from backend_utils import restricted_target
        from hardware import decode
        from campaign import qa
        rows = load(H / 'plan.json')
        for k, i in enumerate(plan['order']):
            if any(b[0] == k for b in bad):
                r = rows[i]
                m = decode(r)
                qc = qa.circuit(m, r['gammas'], r['betas'], r['start'], measure=True)
                circuits[k] = generate_preset_pass_manager(
                    target=restricted_target(backend, m.qubits), initial_layout=list(range(m.qubits)),
                    optimization_level=3, seed_transpiler=9600000).run(qc)
                recompiled.append(i)
    save(folder / 'backend_properties_at_submission.json', backend.properties().to_dict())
    save(folder / 'recompiled.json', dict(plan_indices=recompiled, inoperable_ops_on_day_target=len(bad)))
    (folder / 'submission_started.json').write_text(now())
    options = {'dynamical_decoupling': {'enable': False}, 'twirling': {'enable_gates': False, 'enable_measure': False}}
    job = SamplerV2(mode=backend, options=options).run(circuits, shots=SHOTS)
    save(folder / 'job.json', dict(job_id=job.job_id(), backend=backend.name, submitted_utc=now(), shots=SHOTS,
                                   circuits=len(circuits), options=options, script_sha256=sha(__file__)))
    print('Submitted E1', job.job_id())


# ------------------------------------------------------------------------------------------------- E2
def plan_e2(day, reduced=False, snapshot='S5', target=None):
    """Arms over the 120 frozen logical circuits:
       S0 (R1 ISA, fixed prefix), S_RT (preset opt 3 recompiled on the day target), S_CA (C3 selector, frozen in
       nisq_analysis/results/v3/frozen_selector.json); suppression factorial on S_CA: DD only, twirling only,
       DD+twirling (reduced: DD+twirling only); readout calibration: all-0 / all-1 / 8 random product states on the
       union of measured qubits (10 circuits x 4096 shots)."""
    sel_file = ROOT / 'nisq_analysis' / 'results' / 'v3' / 'frozen_selector.json'
    selector = load(sel_file) if sel_file.exists() else None
    arms = ['S0', 'S_RT', 'S_CA'] + (['S_CA+DD+TW'] if reduced else ['S_CA+DD', 'S_CA+TW', 'S_CA+DD+TW'])
    units = 0.0
    for a in arms:
        units += 120 * (TWIRL_FACTOR if 'TW' in a else 1.0)
    units += 10 * REM_SHOTS / SHOTS
    est = units * BASE_S_PER_CIRCUIT
    order_seed = 9700000 + day
    plan = dict(campaign='E2', day=day, reduced=reduced, created_utc=now(), backend=BACKEND, arms=arms,
                circuits_per_arm=120, rem_circuits=10, rem_shots=REM_SHOTS, shots=SHOTS, order_seed=order_seed,
                interleaving='all PUBs of the day shuffled together (rng order_seed), one Batch',
                dd_sequence='XpXm (explicit, recorded)', twirling=dict(enable_gates=True, enable_measure=False,
                                                                     num_randomizations=32, shots_per_randomization=32),
                selector=selector, selector_frozen=selector is not None,
                qpu_estimate_s=round(est, 1), qpu_estimate_with_margin_s=round(est * 1.3, 1),
                script_sha256=sha(__file__),
                acceptance='>=3 distinct calibration days (properties at execution time); all arms each day')
    save(OUT / f'e2_day{day}' / 'plan_e2.json', plan)
    print(f'E2 day {day} ({"reduced" if reduced else "full"}): arms {arms}; QPU ~{est:.1f} s/day '
          f'(~{est * 1.3:.0f} s with 30% margin); selector frozen: {selector is not None}')
    return plan


def _compile_day_arms(backend, plan):
    from qiskit.transpiler import generate_preset_pass_manager
    from hardware import decode
    from campaign import qa
    rows = load(H / 'plan.json')
    byidx = r1_circuits_by_plan_index()
    sel = plan['selector']
    if sel is None:
        raise SystemExit('C3 selector not frozen (nisq_analysis/results/v3/frozen_selector.json): S_CA undefined.')
    import c3_select as C3
    # calibration of the day -> targets without inoperable elements (same build_targets as the offline study)
    key = C3.day_state(C3.calibration_from_properties(backend.properties().to_dict()))
    day_target = C3.T3.STATE['S'][key]['target']
    pubs, choices = [], []
    for i, r in enumerate(rows):
        m = decode(r)
        qc = qa.circuit(m, r['gammas'], r['betas'], r['start'], measure=True)
        pubs.append(('S0', i, byidx[i]))
        pubs.append(('S_RT', i, generate_preset_pass_manager(target=day_target, optimization_level=3,
                                                             seed_transpiler=9700000).run(qc)))
        if r['depth'] == 0:  # p = 0 circuits: no entangling layer, C3 pool not defined -> S_CA = S_RT
            ca, info = pubs[-1][2], dict(candidate='S_RT (p=0)')
        else:
            ca, info = C3.select(i, key, sel)  # same candidate pool and frozen rule as the offline study
        choices.append(dict(plan_index=i, **info))
        for a in plan['arms']:
            if a.startswith('S_CA'):
                pubs.append((a, i, ca))
    bad = {(a, i): C3.isa_violations(isa, backend.target) for a, i, isa in pubs}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise SystemExit(f'{len(bad)} circuits use instructions the live backend does not offer: {list(bad.items())[:3]}')
    return pubs, choices


def rem_circuits(qubits, n_random=8, seed=9700500):
    from qiskit import QuantumCircuit
    rng = np.random.default_rng(seed)
    states = [np.zeros(len(qubits), int), np.ones(len(qubits), int)] + \
        [rng.integers(0, 2, len(qubits)) for _ in range(n_random)]
    out = []
    for s in states:
        qc = QuantumCircuit(max(qubits) + 1, len(qubits))
        for k, (q, b) in enumerate(zip(qubits, s)):
            if b:
                qc.x(q)
        qc.measure(list(qubits), list(range(len(qubits))))
        out.append((s.tolist(), qc))
    return out


def submit_e2(day, approved, reduced=False):
    folder = OUT / f'e2_day{day}'
    if (folder / 'job.json').exists() or (folder / 'submission_started.json').exists():
        raise SystemExit(f'E2 day {day} already submitted (or ambiguous prior attempt).')
    plan = plan_e2(day, reduced)
    require_approval(plan['qpu_estimate_s'], approved)
    from qiskit_ibm_runtime import Batch, SamplerV2
    svc = service()
    backend = svc.backend(BACKEND, use_fractional_gates=False)
    pubs, choices = _compile_day_arms(backend, plan)
    save(folder / 'c3_choices.json', choices)
    import common as C
    measured = sorted({q for _, _, isa in pubs for q in C.measured_physical_qubits(isa)})
    rem = rem_circuits(measured)
    order = np.random.default_rng(plan['order_seed']).permutation(len(pubs)).tolist()
    save(folder / 'pubs_index.json', [dict(pos=k, arm=pubs[i][0], plan_index=pubs[i][1]) for k, i in enumerate(order)])
    save(folder / 'rem_states.json', dict(qubits=measured, states=[s for s, _ in rem]))
    save(folder / 'backend_properties_at_submission.json', backend.properties().to_dict())
    (folder / 'submission_started.json').write_text(now())
    jobs = {}
    with Batch(backend=backend) as batch:
        groups = {'off': [], 'DD': [], 'TW': [], 'DD+TW': []}
        for k, i in enumerate(order):
            arm = pubs[i][0]
            key = 'DD+TW' if arm.endswith('DD+TW') else 'DD' if arm.endswith('+DD') else 'TW' if arm.endswith('+TW') else 'off'
            groups[key].append((k, pubs[i][2]))
        for key, items in groups.items():
            if not items:
                continue
            opts = {'dynamical_decoupling': {'enable': 'DD' in key, 'sequence_type': 'XpXm'},
                    'twirling': {'enable_gates': 'TW' in key, 'enable_measure': False,
                                 'num_randomizations': 32, 'shots_per_randomization': 32}}
            job = SamplerV2(mode=batch, options=opts).run([c for _, c in items], shots=SHOTS)
            jobs[key] = dict(job_id=job.job_id(), positions=[k for k, _ in items], options=opts)
        rj = SamplerV2(mode=batch).run([c for _, c in rem], shots=REM_SHOTS)
        jobs['REM'] = dict(job_id=rj.job_id(), circuits=len(rem))
    save(folder / 'job.json', dict(jobs=jobs, backend=backend.name, submitted_utc=now(), script_sha256=sha(__file__)))
    print('Submitted E2 day', day, {k: v['job_id'] for k, v in jobs.items()})


# ------------------------------------------------------------------------------------------------- collect
def collect(round_name):
    folder = OUT / round_name
    meta = load(folder / 'job.json')
    svc = service()
    jobs = meta['jobs'] if 'jobs' in meta else {'main': dict(job_id=meta['job_id'])}
    status = {}
    for key, j in jobs.items():
        job = svc.job(j['job_id'])
        st = str(job.status()).split('.')[-1]
        status[key] = st
        if st not in ('DONE', 'COMPLETED'):
            continue
        res = job.result()
        save(folder / f'counts_{key}.json', [pub.data.meas.get_counts() for pub in res])
        save(folder / f'shots_{key}.json', [pub.data.meas.get_bitstrings() for pub in res])
        met = job.metrics()
        save(folder / f'metrics_{key}.json', met)
        start = (met.get('timestamps') or {}).get('running')
        if start:
            props = svc.backend(meta['backend']).properties(datetime=datetime.fromisoformat(start.replace('Z', '+00:00')))
            save(folder / f'backend_properties_at_execution_{key}.json', props.to_dict() if props else None)
        try:
            save(folder / f'job_inputs_{key}.json', {k: str(v) for k, v in job.inputs.items()})
        except Exception as ex:  # inputs are informative only
            save(folder / f'job_inputs_{key}.json', dict(error=type(ex).__name__))
    save(folder / 'status.json', dict(status=status, checked_utc=now()))
    print(round_name, status)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['plan-e1', 'submit-e1', 'plan-e2', 'submit-e2', 'collect'])
    ap.add_argument('--day', type=int, default=1)
    ap.add_argument('--reduced', action='store_true')
    ap.add_argument('--approved-qpu-seconds', type=float, default=None)
    ap.add_argument('--round', default=None)
    a = ap.parse_args()
    if a.command == 'plan-e1':
        plan_e1()
    elif a.command == 'submit-e1':
        submit_e1(a.approved_qpu_seconds)
    elif a.command == 'plan-e2':
        plan_e2(a.day, a.reduced)
    elif a.command == 'submit-e2':
        submit_e2(a.day, a.approved_qpu_seconds, a.reduced)
    else:
        collect(a.round)
