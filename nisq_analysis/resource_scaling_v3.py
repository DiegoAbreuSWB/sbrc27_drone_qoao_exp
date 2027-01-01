"""Compile-only resource scaling (8..64 links) with TRUE swap networks (v3). Projection, not measurement.

Why v3: the v2 strategies R3/R4 were not swap networks: Qiskit 2.4 preset level 3 runs ElidePermutations, which
deletes the explicit SWAPs and re-routes the circuit with Sabre (finding F1, results/LEIA_v2_STATUS.md). v3 builds
the odd-even network gate by gate (swapnet.swap_network) and compiles it with a pass manager that only translates
the basis and merges single-qubit gates; swapnet.compile_network asserts that the compiled two-qubit count equals
the theoretical count and that every gate stays on the chosen line.

Same instances and angles as v2 (spread geometry, seed 9400000+n, previous = alternating channels, gamma=.7,
beta=.3, p=1,2), snapshot S5 (ibm_fez), v3 targets (inoperable elements absent, so they cannot be used).
  R0  prefix_opt1     copied verbatim from the v2 table (reproduction of the published resource table)
  R2  noise_aware     copied verbatim from the v2 table (preset level 3 on the full device, Sabre)
  R2b noise_aware_v3  preset level 3 on the v3 target (dead elements absent), same seed as R2
  R5  swapnet_cz      true odd-even network on a high-fidelity line, CZ basis (ZZ+SWAP = 3 CZ, ZZ = 2 CZ)
  R6  swapnet_frac    R5 with native fractional RZZ for ZZ-only positions (ZZ+SWAP stays 3 CZ)
log10 ESP_lambda: every error multiplied by lambda (a [PROJ] of better hardware, not a measurement).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from qiskit.transpiler import generate_preset_pass_manager

import common as C
import swapnet as SN
from resource_scaling import LAMBDAS, SIZES, scaled_log_esp
from transpilation_study import two_qubit_stats

sys.path.insert(0, str(C.REPO / 'effectiveness_study'))
from campaign import ch, qa  # noqa: E402

OUT = C.OUT / 'v3'
SEED = 9600000


def _edge_ok(target, kind, a, b):
    return target[kind].get((a, b)) is not None or target[kind].get((b, a)) is not None


LINE_SEEDS = 12


def candidate_lines(tg, n):
    """Distinct high-fidelity lines from LINE_SEEDS runs of swapnet.good_line (randomised search on the CZ graph)."""
    seen, out = set(), []
    for k in range(LINE_SEEDS):
        line = tuple(int(q) for q in SN.good_line(tg, n, seed=20261213 + k))
        key = min(line, line[::-1])
        if key not in seen:
            seen.add(key)
            out.append(list(line))
    return out


def pick_line(tg, frac, n, info, depth):
    """Best line for the network actually built (calibration-aware, C3 style): rank candidate lines with
    swapnet.rank_lines (per-edge CZ/RZZ usage of the network x per-edge error, plus readout and sx).
    R5 and R6 use the SAME line, the best one whose edges all have an operational RZZ, so R6 - R5 isolates the
    effect of fractional gates; R5_best_cz_line uses the best CZ line when it differs."""
    cands = candidate_lines(tg, n)
    rzz_ok = [l for l in cands if all(_edge_ok(frac, 'rzz', l[i], l[i + 1]) for i in range(n - 1))]
    best_cz = SN.rank_lines(tg, np.array(cands), info, mode='cz', top=1)[0]
    best_fr = SN.rank_lines(frac, np.array(rzz_ok), info, mode='frac_merged', top=1)[0] if rzz_ok else None
    return dict(candidates=len(cands), rzz_valid=len(rzz_ok), best_cz=best_cz[1], best_cz_score=best_cz[0],
                common=(best_fr[1] if best_fr else None), common_score_frac=(best_fr[0] if best_fr else None))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tg, frac, cal, dead = SN.build_targets('S5')
    v2 = pd.read_csv(C.OUT / 'resource_scaling.csv')
    rows, lines = [], {}
    for n in SIZES:
        m = ch.build_model(ch.scenario('spread', n, 9400000 + n), 1, np.arange(n) % 2)
        for p in (1, 2):
            info = SN.network_cost(m, p)
            L = pick_line(tg, frac, n, info, p)
            lines[f'{n}_p{p}'] = L
            line_cz, line_fr = L['best_cz'], L['common']
            gam, bet = [.7] * p, [.3] * p
            for name in ('R0_prefix_opt1', 'R2_noise_aware'):
                r = v2[(v2.links == n) & (v2.depth_p == p) & (v2.strategy == name)].iloc[0].to_dict()
                r['source'] = 'v2 table (copied)'
                rows.append(r)
            variants = {}
            t = time.perf_counter()
            qc = qa.circuit(m, gam, bet, measure=True)
            variants['R2b_noise_aware_v3'] = (generate_preset_pass_manager(
                target=tg, optimization_level=3, seed_transpiler=SEED).run(qc), time.perf_counter() - t, tg, None)
            arms = [('R5_swapnet_cz', 'cz', line_fr, tg), ('R6_swapnet_frac', 'frac_merged', line_fr, frac)]
            if line_cz != line_fr and line_cz[::-1] != line_fr:
                arms.append(('R5_best_cz_line', 'cz', line_cz, tg))
            for name, mode, line, tgt in arms:
                t = time.perf_counter()
                isa, info = SN.compile_network(m, gam, bet, None, line, tg, frac, mode=mode)
                variants[name] = (isa, time.perf_counter() - t, tgt, info)
            for name, (isa, secs, tgt, info) in variants.items():
                phys = C.measured_physical_qubits(isa)
                row = dict(links=n, depth_p=p, strategy=name, logical_pairs=len(m.quadratic) * p, compile_s=secs,
                           inoperable_ops=SN.circuit_uses_inoperable(isa, dead),
                           physical_qubits=' '.join(map(str, sorted(phys))), source='v3 compiled',
                           **two_qubit_stats(isa))
                if info is not None:
                    row.update(theory_cz=info['theory']['cz'], theory_rzz=info['theory']['rzz'],
                               line=' '.join(map(str, info['line'])))
                for lam in LAMBDAS:
                    row[f'log10_esp_lambda_{lam}'] = scaled_log_esp(isa, tgt, phys, lam) / np.log(10)
                if n <= 12:
                    from transpilation_study import ideal_probs
                    ideal = ideal_probs(qc, C.measured_physical_qubits(qc))
                    row['tv_noiseless'] = SN.noiseless_tv(isa, ideal)
                    assert row['tv_noiseless'] < 1e-5, (n, p, name, row['tv_noiseless'])
                assert row['inoperable_ops'] == 0, (n, p, name)
                rows.append(row)
                print(n, p, name, row['two_qubit'], round(row['log10_esp_lambda_1.0'], 2), f'{secs:.1f}s', flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'resource_scaling_v3.csv', index=False)
    (OUT / 'resource_scaling_v3_lines.json').write_text(json.dumps(lines, indent=1))
    print('done')


if __name__ == '__main__':
    main()
