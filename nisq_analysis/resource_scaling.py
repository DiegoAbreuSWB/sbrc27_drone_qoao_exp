"""Compile-only resource scaling of the channel QUBO (8..64 links) under each compilation strategy.

Same instances and angles as effectiveness_study/channels.py::resources() (spread geometry,
seed 9400000+n, previous = alternating channels, gamma=.7, beta=.3, p=1,2). No simulation,
no execution: counts of two-qubit gates, two-qubit depth and estimated success probability
(ESP) under the ibm_fez calibration snapshot S5, plus the ESP obtained if every error rate
were scaled by lambda (a projection, not a measurement). S5 reports qubits 72 and 148 (sx error 1.0) and
coupler 32-33 (CZ error 1.0) as inoperable: lines avoid them, and a circuit that uses any of them gets
ESP = 0 (log = -inf) and a count in inoperable_ops. (A first version clamped those errors at 0.999999 and
let the 64-qubit line cross qubit 148, which produced meaningless log10 ESP values near -3400.)
  R0 prefix_opt1   reproduction of the existing resource table (validation)
  R2 noise_aware   full device, preset opt. 3 (Sabre)
  R3 swapnet_line  QAOA swap network on a high-fidelity line of n qubits, opt. 3
  R4 frac_swapnet  R3 with native fractional RZZ
"""
import sys
import time

import numpy as np
import pandas as pd
from qiskit.transpiler import generate_preset_pass_manager

import common as C
from transpilation_study import (fold_fractional, log_esp, snapshot_targets, swap_network_circuit,
                                 two_qubit_stats)

sys.path.insert(0, str(C.REPO / 'effectiveness_study'))
from campaign import ch, qa  # noqa: E402
from backend_utils import restricted_target  # noqa: E402

SIZES = [8, 12, 16, 24, 32, 48, 64]
LAMBDAS = [1.0, 0.5, 0.2, 0.1]


def good_line(cal, n, restarts=400, seed=20261213):
    """Randomized Warnsdorff search for simple paths of n operational qubits; keep the best score."""
    dead = {q for q in range(len(cal.sx)) if cal.sx[q] >= 0.5 or cal.readout[q] >= 0.5}
    adj = {}
    for (a, b), err in cal.cz.items():
        if err < 0.5 and a not in dead and b not in dead:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    rng = np.random.default_rng(seed)
    score = lambda p: sum(np.log1p(-cal.cz[tuple(sorted((p[k], p[k + 1])))]) for k in range(n - 1)) + \
        float(np.log1p(-cal.readout[list(p)]).sum()) + float(np.log1p(-cal.sx[list(p)]).sum())
    best, best_score = None, -np.inf
    starts = list(adj)
    attempt = 0
    # keep sampling until `restarts` attempts are done AND a line exists (cap 200k attempts)
    while attempt < restarts or (best is None and attempt < 200_000):
        attempt += 1
        path = [int(rng.choice(starts))]
        seen = {path[0]}
        while len(path) < n:
            options = [q for q in adj[path[-1]] if q not in seen]
            if not options:
                break
            onward = [len([x for x in adj[q] if x not in seen]) for q in options]
            low = min(onward)
            pick = int(rng.choice([q for q, o in zip(options, onward) if o == low]))
            path.append(pick)
            seen.add(pick)
        if len(path) == n and score(path) > best_score:
            best, best_score = path, score(path)
    if best is None:
        raise RuntimeError(f'no line of {n} operational qubits found')
    return best


INOPERABLE = 0.5  # calibration error >= 0.5 marks a qubit/coupler the device reports as unusable (error 1.0 in S5)


def inoperable_ops(isa, target, phys):
    """Number of operations (gates and measurements) placed on elements whose calibrated error is >= INOPERABLE."""
    bad = 0
    for inst in isa.data:
        name = inst.operation.name
        if name in ('barrier', 'measure') or name not in target.operation_names:
            continue
        props = target[name].get(tuple(isa.find_bit(q).index for q in inst.qubits))
        bad += int(props is not None and props.error is not None and props.error >= INOPERABLE)
    return bad + sum(int(target['measure'][(q,)].error >= INOPERABLE) for q in phys)


def scaled_log_esp(isa, target, phys, lam):
    """log ESP with every error multiplied by lam (a projection). -inf when the circuit uses an inoperable element:
    no error rescaling makes a broken element usable, so no finite value is reported."""
    if inoperable_ops(isa, target, phys):
        return float('-inf')
    total = 0.0
    for inst in isa.data:
        name = inst.operation.name
        if name in ('barrier', 'measure') or name not in target.operation_names:
            continue
        props = target[name].get(tuple(isa.find_bit(q).index for q in inst.qubits))
        if props is not None and props.error is not None:
            total += np.log1p(-lam * props.error)
    for q in phys:
        total += np.log1p(-lam * target['measure'][(q,)].error)
    return float(total)


def main():
    cal = C.load_snapshot('S5')
    target, frac = snapshot_targets(cal)
    from qiskit_ibm_runtime.fake_provider import FakeFez
    fake = FakeFez()
    previous = pd.read_csv(C.REPO / 'effectiveness_study/results/resources/compiled_resources.csv')
    rows = []
    for n in SIZES:
        m = ch.build_model(ch.scenario('spread', n, 9400000 + n), 1, np.arange(n) % 2)
        line = good_line(cal, n)
        for p in [1, 2]:
            gam, bet = [.7] * p, [.3] * p
            qc = qa.circuit(m, gam, bet, measure=True)
            line_qc, _ = swap_network_circuit(m, gam, bet)
            variants = {}
            t = time.perf_counter()
            variants['R0_prefix_opt1'] = (generate_preset_pass_manager(
                target=restricted_target(fake, n), optimization_level=1, initial_layout=list(range(n)),
                seed_transpiler=9400000).run(qc), time.perf_counter() - t, target)
            t = time.perf_counter()
            variants['R2_noise_aware'] = (generate_preset_pass_manager(
                target=target, optimization_level=3, seed_transpiler=9600000).run(qc), time.perf_counter() - t, target)
            t = time.perf_counter()
            variants['R3_swapnet_line'] = (generate_preset_pass_manager(
                target=target, optimization_level=3, initial_layout=line, seed_transpiler=9600000).run(line_qc),
                time.perf_counter() - t, target)
            t = time.perf_counter()
            variants['R4_frac_swapnet'] = (fold_fractional(generate_preset_pass_manager(
                target=frac, optimization_level=3, initial_layout=line, seed_transpiler=9600000).run(line_qc), frac),
                time.perf_counter() - t, frac)
            for name, (isa, secs, tgt) in variants.items():
                phys = C.measured_physical_qubits(isa)
                row = dict(links=n, depth_p=p, strategy=name, logical_pairs=len(m.quadratic) * p,
                           compile_s=secs, inoperable_ops=inoperable_ops(isa, tgt, phys),
                           physical_qubits=' '.join(map(str, sorted({isa.find_bit(q).index for inst in isa.data
                                                                    for q in inst.qubits}))),
                           **two_qubit_stats(isa))
                # R0 was compiled for the FakeFez restricted prefix; score it on S5 with the same physical qubits.
                for lam in LAMBDAS:
                    row[f'log10_esp_lambda_{lam}'] = scaled_log_esp(isa, tgt, phys, lam) / np.log(10)
                rows.append(row)
                print(n, p, name, row['two_qubit'], round(row['log10_esp_lambda_1.0'], 2), 'inoperable', row['inoperable_ops'], f'{secs:.1f}s', flush=True)
            ref = previous[(previous.links == n) & (previous.depth_p == p)].two_qubit_gates.item()
            got = [r for r in rows if r['links'] == n and r['depth_p'] == p and r['strategy'] == 'R0_prefix_opt1'][0]['two_qubit']
            assert got == ref, f'R0 does not reproduce the published resource table at n={n}, p={p}: {got} vs {ref}'
        pd.DataFrame(rows).to_csv(C.OUT / 'resource_scaling.csv', index=False)
    print('done')


if __name__ == '__main__':
    main()
