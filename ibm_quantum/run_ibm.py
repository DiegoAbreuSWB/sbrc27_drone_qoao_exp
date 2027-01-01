"""Prepare locally, submit explicitly, and collect IBM Quantum QAOA experiments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, qpy
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'article_model'))
import run_article_extended_experiments as base
import compact_conflict_qubo as compact


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def validate_run(out):
    manifest = load(out/'manifest.json')
    for name, expected in manifest['source_sha256'].items():
        actual = hashlib.sha256((ROOT/'article_model'/name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Article model changed since preparation: {name}')
    if hashlib.sha256((out/'plan.json').read_bytes()).hexdigest() != manifest['plan_sha256']:
        raise ValueError('Prepared plan changed. Prepare a new run instead of editing plan.json.')
    return manifest


def circuit(model, gammas, betas, measured=False):
    qc = QuantumCircuit(model.qubits)
    qc.h(range(model.qubits))
    scale = max(1., *(abs(float(v)) for v in model.linear), *(abs(v) for v in model.quadratic.values()))
    for gamma, beta in zip(gammas, betas):
        for i, value in enumerate(model.linear):
            qc.rz(-gamma * float(value) / scale, i)
        for (i, j), value in model.quadratic.items():
            qc.rz(-gamma * value / (2 * scale), i)
            qc.rz(-gamma * value / (2 * scale), j)
            qc.rzz(gamma * value / (2 * scale), i, j)
        qc.rx(2 * beta, range(model.qubits))
    if measured:
        qc.measure_all()
    return qc


def energy_array(model):
    return np.array([compact.cost(model, tuple((i >> q) & 1 for q in range(model.qubits)))
                     for i in range(2 ** model.qubits)])


def reconstruct(item):
    cfg = next(dict(c) for c in base.CONFIGS if c['name'] == item['scenario'])
    tasks = base.generate_instance(cfg, item['seed'])
    feasible, costs = base.build_costs(tasks, cfg)
    assignment, _ = base.greedy_arrival(tasks, feasible, costs, cfg)
    model = compact.build_compact_qubo_from_instance(tasks, feasible, costs, assignment,
        max_pairs=item['qubits'] // 2, name=item['id'], config=cfg)
    return cfg, tasks, costs, assignment, model


def optimize(model, p, cfg):
    energies = energy_array(model)
    def objective(x):
        probs = Statevector.from_instruction(circuit(model, x[:p], x[p:])).probabilities()
        return float(probs @ energies)
    # Grid for p=1, then deterministic multistart optimization for every depth.
    grid = [(g, b) for g in np.linspace(0, 2 * np.pi, 19)
            for b in np.linspace(0, np.pi / 2, 19)]
    g, b = min(grid, key=lambda gb: objective([gb[0]] * p + [gb[1]] * p))
    rng = np.random.default_rng(cfg['seed'] + p)
    starts = [np.array([g] * p + [b] * p)]
    starts += [np.r_[rng.uniform(0, 2*np.pi, p), rng.uniform(0, np.pi/2, p)]
               for _ in range(cfg['optimizer_starts'] - 1)]
    best_x = starts[0]
    best_value = objective(best_x)
    evaluations = len(grid)
    for x in starts:
        result = minimize(objective, x, method='COBYLA',
                          options={'maxiter': cfg['optimizer_maxiter'], 'rhobeg': .3})
        evaluations += int(result.nfev)
        if result.fun < best_value:
            best_x, best_value = result.x, float(result.fun)
    return list(best_x[:p]), list(best_x[p:]), evaluations


def metrics(item, probabilities):
    cfg, tasks, costs, assignment, model = reconstruct(item)
    energies = energy_array(model)
    optimum, worst = float(energies.min()), float(energies.max())
    p_opt = mean = full_feasible = compact_feasible = full_cost = 0.
    for key, prob in probabilities.items():
        bits = tuple(int(v) for v in key[::-1])
        value = compact.cost(model, bits)
        p_opt += prob * int(abs(value - optimum) < 1e-8)
        mean += prob * value
        compact_feasible += prob * int(all(not(bits[2*j] == 0 and bits[2*j+1] == 1)
                                          for j in range(len(model.pairs))))
        decoded = compact.decode_to_assignment(model, bits, assignment)
        evaluated = base.evaluate_assignment('decoded', decoded, tasks, costs, cfg)
        full_feasible += prob * int(evaluated['local_overflow'] == evaluated['edge_overflow'] == 0)
        full_cost += prob * evaluated['total_cost']
    return {'expected_compact_cost': mean, 'p_optimal': p_opt,
            'normalized_gap': (mean-optimum)/max(worst-optimum, 1e-12),
            'compact_feasible_probability': compact_feasible,
            'full_schedule_feasible_probability': full_feasible,
            'expected_full_penalized_cost': full_cost, 'optimum_compact_cost': optimum}


def prepare(cfg, out):
    out.mkdir(parents=True, exist_ok=False)
    selected = []
    for n in cfg['qubits']:
        candidates = []
        for index, scenario in enumerate(base.CONFIGS):
            for offset in range(50):
                item = {'scenario': scenario['name'], 'seed': 50000+index*10000+offset,
                        'qubits': n, 'id': f'{scenario["name"]}_{offset}_{n}q'}
                *_, model = reconstruct(item)
                if model.qubits == n:
                    candidates.append(item)
                    if len(candidates) == cfg['instances_per_size']:
                        break
            if len(candidates) == cfg['instances_per_size']:
                break
        if len(candidates) < cfg['instances_per_size']:
            raise ValueError(f'Not enough instances with {n} qubits. Reduce instances_per_size.')
        selected.extend(candidates)
    plan = []
    for item in selected:
        *_, model = reconstruct(item)
        for p in cfg['depths']:
            print(f'Optimizing {item["id"]}, p={p}', flush=True)
            gammas, betas, nfev = optimize(model, p, cfg)
            probs = Statevector.from_instruction(circuit(model, gammas, betas)).probabilities_dict()
            row = dict(item, depth=p, gammas=gammas, betas=betas, optimizer_evaluations=nfev,
                       linear=model.linear.tolist(), quadratic=[[i,j,v] for (i,j),v in model.quadratic.items()])
            row['ideal'] = metrics(item, probs)
            uniform = {format(i, f'0{model.qubits}b'): 1/2**model.qubits for i in range(2**model.qubits)}
            row['uniform'] = metrics(item, uniform)
            for rep in range(cfg['repetitions']):
                plan.append(dict(row, repetition=rep))
            save(out / 'plan.json', plan)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'article_model').glob('*.py')}
    save(out / 'manifest.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
         'config': cfg, 'source_sha256': hashes,
         'plan_sha256': hashlib.sha256((out/'plan.json').read_bytes()).hexdigest(),
         'versions': {k: importlib.metadata.version(k) for k in ['numpy','scipy','qiskit','qiskit-ibm-runtime']},
         'circuit_count': len(plan), 'total_shots': len(plan)*cfg['shots'],
         'note': 'Frozen simulator-optimized angles; compact surrogate, not full QUBO; selection independent of QAOA success.'})
    print(f'Prepared {len(plan)} circuits / {len(plan)*cfg["shots"]} shots in {out}')


def service(cfg):
    from qiskit_ibm_runtime import QiskitRuntimeService
    token = os.environ.get('IBM_QUANTUM_API_KEY')
    instance = os.environ.get('IBM_QUANTUM_INSTANCE') or cfg.get('instance')
    if not token:
        path = Path(cfg['api_key_file']).expanduser()
        if not path.exists():
            raise ValueError('API key file missing. Set api_key_file or IBM_QUANTUM_API_KEY.')
        credentials = load(path)
        if isinstance(credentials, str):
            token = credentials
        elif isinstance(credentials, dict):
            # IBM Cloud downloaded API-key files commonly use "apikey".
            token = next((credentials[k] for k in ['apikey','api_key','apiKey','token','IBM_QUANTUM_API_KEY']
                          if isinstance(credentials.get(k), str) and credentials[k].strip()), None)
            instance = instance or credentials.get('instance') or credentials.get('crn')
    if not token or not token.strip():
        raise ValueError('No recognized API-key field. Expected apikey, api_key, apiKey or token.')
    kwargs = dict(channel='ibm_quantum_platform', token=token.strip())
    if instance:
        kwargs['instance'] = instance
    return QiskitRuntimeService(**kwargs)


def submit(out):
    from qiskit_ibm_runtime import SamplerV2
    if (out/'job.json').exists():
        raise ValueError('Job already recorded. Use collect; do not resubmit this directory.')
    manifest, plan = validate_run(out), load(out/'plan.json')
    cfg = manifest['config']
    svc = service(cfg)
    backend = (svc.backend(cfg['backend']) if cfg['backend'] else
               svc.least_busy(operational=True, simulator=False, min_num_qubits=max(r['qubits'] for r in plan)))
    if getattr(backend, 'simulator', False):
        raise ValueError('A physical backend is required.')
    pm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=cfg['seed'])
    circuits, compiled = [], []
    for row in plan:
        *_, model = reconstruct(row)
        isa = pm.run(circuit(model, row['gammas'], row['betas'], measured=True))
        circuits.append(isa)
        compiled.append({'instance': row['id'], 'depth_p': row['depth'], 'repetition': row['repetition'],
                         'compiled_depth': isa.depth(), 'operations': dict(isa.count_ops()),
                         'two_qubit_gates': sum(len(x.qubits)==2 and not getattr(x.operation, '_directive', False)
                                                for x in isa.data),
                         'layout': str(isa.layout)})
    save(out/'compiled.json', compiled)
    with (out/'circuits.qpy').open('wb') as f:
        qpy.dump(circuits, f)
    props = backend.properties()
    if props is not None:
        save(out/'backend_properties.json', props.to_dict())
    options = {'max_execution_time': cfg['max_execution_time'],
               'dynamical_decoupling': {'enable': cfg['dynamical_decoupling']},
               'twirling': {'enable_gates': cfg['gate_twirling'], 'enable_measure': False}}
    # An exclusive submission marker prevents accidental duplicate consumption.
    marker = out/'submission_started.json'
    with marker.open('x', encoding='utf-8') as f:
        json.dump({'backend': backend.name, 'started_utc': datetime.now(timezone.utc).isoformat()}, f)
    print(f'Submitting {len(circuits)} circuits to {backend.name}', flush=True)
    job = SamplerV2(mode=backend, options=options).run(circuits, shots=cfg['shots'])
    save(out/'job.json', {'job_id': job.job_id(), 'backend': backend.name,
                         'submitted_utc': datetime.now(timezone.utc).isoformat()})
    print(f'Job: {job.job_id()}. Run collect later; no need to keep this process open.')


def collect(out, svc=None):
    cfg = validate_run(out)['config']
    info = load(out/'job.json')
    job = (svc or service(cfg)).job(info['job_id'])
    status = str(job.status())
    print('Job status:', status)
    save(out/'job_status.json', {'status': status})
    if status.upper().split('.')[-1] not in ['DONE', 'COMPLETED']:
        if status.upper().split('.')[-1] in ['ERROR', 'CANCELLED']:
            raise RuntimeError('IBM job failed or was cancelled; inspect IBM dashboard.')
        print('Results not ready. Run collect again later.')
        return False
    result = job.result()
    plan = load(out/'plan.json')
    if len(result) != len(plan):
        raise ValueError('Result count does not match plan.')
    rows = []
    for i, (item, pub) in enumerate(zip(plan, result)):
        counts = pub.data.meas.get_counts()
        save(out/f'counts_{i:04d}.json', counts)
        shots = sum(counts.values())
        measured = metrics(item, {k:v/shots for k,v in counts.items()})
        p = measured['p_optimal']
        # Wilson interval: shot uncertainty only, not variation across device runs.
        z = 1.95996398454
        center = (p+z*z/(2*shots))/(1+z*z/shots)
        half = z*math.sqrt(p*(1-p)/shots+z*z/(4*shots*shots))/(1+z*z/shots)
        row = {k:item[k] for k in ['id','scenario','seed','qubits','depth','repetition']}
        row.update(job_id=info['job_id'], backend=info['backend'], shots=shots,
                   p_optimal_ci95_low=center-half, p_optimal_ci95_high=center+half, **measured)
        row.update({f'ideal_{k}':v for k,v in item['ideal'].items()})
        row.update({f'uniform_{k}':v for k,v in item['uniform'].items()})
        rows.append(row)
    with (out/'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(out/'runtime_metrics.json', job.metrics())
    print(f'Saved {len(rows)} rows to {out / "results.csv"}')
    return True


def watch(out):
    cfg = validate_run(out)['config']
    svc = service(cfg)
    while not collect(out, svc):
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','submit','collect','watch','backends'])
    parser.add_argument('--config', type=Path, default=ROOT/'config.json')
    parser.add_argument('--run', type=Path, default=ROOT/'runs'/'pilot')
    args = parser.parse_args()
    cfg = load(args.config)
    for key in ['instances_per_size','shots','repetitions','optimizer_starts','optimizer_maxiter','max_execution_time']:
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] <= 0:
            raise ValueError(f'{key} must be a positive integer.')
    if not cfg['qubits'] or any(n not in [2,4,6,8] for n in cfg['qubits']):
        raise ValueError('qubits must contain 2, 4, 6 or 8.')
    if not cfg['depths'] or any(p not in [1,2,3] for p in cfg['depths']):
        raise ValueError('depths must contain 1, 2 or 3.')
    if args.command == 'prepare':
        prepare(cfg, args.run.resolve())
    elif args.command == 'backends':
        for backend in service(cfg).backends(operational=True, simulator=False):
            print(backend.name, 'qubits=', backend.num_qubits)
    elif args.command == 'submit':
        submit(args.run.resolve())
    elif args.command == 'watch':
        watch(args.run.resolve())
    else:
        collect(args.run.resolve())


if __name__ == '__main__':
    main()
