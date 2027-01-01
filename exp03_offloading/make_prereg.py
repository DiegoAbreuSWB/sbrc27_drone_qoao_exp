"""Write preregistration.json for EXP-03 (refuses to overwrite an existing file).

Run once, after the DEV calibration and smoke runs and BEFORE any EVAL instance is generated.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from exp03_offloading import gen, hpc_module as H  # noqa: E402
from exp03_offloading.profiles import PROFILES  # noqa: E402

OWN = ['gen.py', 'solvers.py', 'blocks.py', 'hpc_module.py', 'analysis.py', 'profiles.py', 'run_local.py',
       'calibrate_dev.py', 'make_prereg.py', 'tests/test_exp03.py', 'DEPENDS.txt']
IMPORTED = ['representation_study/instances.py', 'representation_study/lns.py', 'representation_study/qubo_encodings.py',
            'representation_study/qaoa_sim.py', 'representation_study/candidates.py',
            'representation_study/run_representation.py', 'representation_study/metrics.py',
            'complexity_study/models.py', 'ibm_quantum/article_model/run_article_extended_experiments.py',
            'qaoa_core/__init__.py', 'qaoa_core/problem.py', 'qaoa_core/sim.py', 'qaoa_core/backend.py',
            'qaoa_core/train.py', 'classical_benchmark/stats_utils.py']


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    out = HERE / 'preregistration.json'
    if out.exists():
        raise SystemExit('preregistration.json already exists (frozen); refusing to overwrite')
    std = PROFILES['standard']
    cal = json.loads((HERE / 'results' / 'dev_calibration.json').read_text(encoding='utf-8'))
    specs = H.instance_specs(std)
    pre = dict(
        experiment='EXP-03 Task offloading with more representative constraints', hpc_experiment_id=H.EXPERIMENT_ID,
        created_utc=datetime.now(timezone.utc).isoformat(), frozen_before='any EVAL instance of the standard profile',
        labels={'[CLÁSS]': 'classical solvers, exact block oracle, ideal 2-local optimiser',
                '[SIM-ID]': 'ideal statevector QAOA (LR / standard / warm) and uniform sampling as block solvers',
                '[SIM-R]': 'not used: noise is NOT evaluated in EXP-03 (see noise)'},
        seen_before_freezing=dict(
            design_exploration=('Ad-hoc seeds 777, 1234, 4242-4251 (extended generator, never EVAL seeds) and the six '
                                'C1 control instances c1_n16_s9101600-9101602 and c1_n32_s9103200-9103202 (C1 EVAL '
                                'seeds) were run while designing the decompositions (exact-oracle LNS, restricted optima, '
                                'MILP, greedy, SA). Observed: the LNS from the PA anchor stalls far above the restricted '
                                'optimum; improved decompositions reduce the gap only modestly. These six C1 instances '
                                'are flagged explored_during_design and a sensitivity analysis excludes them.'),
            smoke_runs='results/smoke (DEV seeds: full_n8/n16 37080000/37160000, c1_n16_s9701600); results seen.',
            timing_probe='two DEV instances (full n=64 rho=1.0 seed 37640005; full n=32 rho=1.5 seed 37320005), standard parameters; results seen.',
            dev_calibration=('results/dev_calibration_v0_label_seeding.json: first run, partition RNG seeded by the '
                             'full method label (bug: different solvers saw different partitions) -> D*=cd. '
                             'Bug fixed (partition RNG depends only on instance, decomposition and block size; solver '
                             'RNG not on the refinement flag); re-run results/dev_calibration.json -> D*=ovl, delta=1.0. '
                             'The pre-defined rule is applied to the corrected run.'),
        ),
        generator=dict(
            module='exp03_offloading/gen.py',
            control='level c1 = representation_study.instances.Instance (C1/SBRC instances, unit demand, capacity one, '
                    'no drop option), adapted without changing costs or cells; LP mass, MILP optimum, greedy anchors and '
                    'lp_pa candidates verified identical to C1 (tests/test_exp03.py).',
            levels={'het': 'heterogeneous workloads w_i, parallel core demands q_i, heterogeneous edge servers (cores, '
                            'per-core speed), task classes with distinct deadlines, drop option',
                    'comm': 'het + input data volumes s_i and channel-limited upload links (edge) / cellular uplink (cloud)',
                    'energy': 'comm + per-UAV battery budget for local computing and transmission',
                    'full': 'energy + time-varying edge cores and link channels'},
            parameters={
                'slot_s': [gen.SLOT_S, 'decision granularity; 16 slots = 4 s window = re-decision period of the article'],
                'horizon_slots': [gen.H, '4 s window'],
                'uavs': ['ceil(n/8)', '8 tasks per UAV per window (frames/inspection jobs)'],
                'edge_servers': ['ceil(n/16)', 'one MEC server per two UAVs; each UAV reaches its 2 nearest servers'],
                'area_m': [gen.AREA_M, 'urban/suburban mission cell; UAV altitude 100 m'],
                'task_classes': [dict(zip(('critical', 'normal', 'background'), gen.CLASS_P)), 'mix of control/alert, '
                                 'perception and delay-tolerant jobs'],
                'priority': [gen.PRIORITY, 'C1 used 9 (critical) and 1 (normal); a middle class is added'],
                'workload_Gcycles': ['lognormal(median 0.8, sigma 0.5) clipped [0.2, 3.0]', 'MEC offloading literature: '
                                     '0.1-5 Gcycles per task (image recognition ~1 Gcycle)'],
                'data_Mbit': ['lognormal(median 2, sigma 0.6) clipped [0.25, 10]', 'compressed images / short clips'],
                'core_demand_q': ['1 if w<0.7, 2 if w<1.5, else 3; malleable: q_eff = min(q, cores of the server)',
                                  'container sizing grows with the job; small servers run big jobs on fewer cores, longer'],
                'f_uav_GHz': [gen.F_UAV, 'single companion-computer core'],
                'f_edge_GHz_per_core': [gen.F_EDGE, 'commodity MEC servers'],
                'f_cloud_GHz_per_core': [gen.F_CLOUD, 'cloud VM core'], 'wan_slots': [gen.WAN, '250 ms WAN latency'],
                'local_energy_J_per_Gcycle': [gen.KAPPA_J_PER_GC, 'kappa f^2 with kappa=1e-27, f=1 GHz'],
                'p_tx_W': [gen.P_TX_W, 'UAV radio transmit power'],
                'edge_link': ['2 MHz channels, log2(1+SNR), SNR 30 dB at 100 m, path-loss exponent 2.5',
                              '4-20 Mbit/s per channel over 0-1 km'],
                'cell_rate_Mbit_s': [gen.CELL_RATE, 'UAV uplink to the macro cell (cloud path)'],
                'battery_fraction': [gen.BATTERY_FRACTION, 'compute/radio share of the battery for the window: half of '
                                     'the energy needed to run all own tasks locally'],
                'tvar_amplitude': [gen.TVAR_AMPL, 'background tenants / mobility: +-35% sinusoid + noise, floor 0'],
                'cost': ['priority*(completion-release) + 20*priority*lateness + 2*energy_J + fees',
                         'latency-weighted objective as in C1, plus UAV energy and resource fees'],
                'soft_deadline_grace_slots': [gen.GRACE, 'late options allowed up to 0.5 s, penalised'],
                'drop_cost': ['priority*(H+GRACE+20*(GRACE+1))', 'larger than any served option; makes every '
                              'instance feasible and gives the tasks-served metric'],
                'contention_rho': ['edge cores and link channels scaled so that nominal demand volume / capacity '
                                   'volume = rho (integer rounding; realised ratios stored)',
                                   'controllable demand/capacity ratio'],
                'cellular_share': [gen.CELL_SHARE, 'cellular uplink sized for 25% of the upload volume at rho=1'],
            },
            paired_design='same seed across levels and contention levels -> same tasks and geometry, only constraints/capacities change',
        ),
        sizes=dict(tasks=std['sizes'], note='n = total tasks; qubits per QAOA subproblem fixed at Q=16 '
                                            '(domain-wall, k=3 -> 2 qubits/task -> 8 tasks/block); joint restricted '
                                            'QUBO needs 2n qubits'),
        seeds=dict(eval_ext='31000000 + 10000*n + o, o in 0..4', eval_c1='9100000 + 100*n + o (C1 formula; n=16/32: '
                   'o 0..9 = the 20 C1 EVAL instances; n=8/64: o 0..4)', dev_ext='37000000 + 10000*n + o',
                   dev_c1='9700000 + 100*n + o', eval_instances=[s['name'] for s in specs]),
        profile_standard=std,
        frozen_dev_calibration=dict(lr_delta=cal['lr_delta'], dstar=cal['dstar'], mean_gap_pct=cal['mean_gap_pct'],
                                    mean_blocks=cal['mean_blocks'], lr_mean_score=cal['lr_mean_score'],
                                    rule_dstar=cal['rule_dstar'], rule_lr=cal['rule_lr'],
                                    file_sha256=sha(HERE / 'results' / 'dev_calibration.json')),
        algorithms=dict(
            exact='MILP HiGHS (time limit 60 s, certified dual bound), CP-SAT (1 worker, 30 s, x100 integer costs)',
            heuristics='greedy arrival (= incumbent A0), priority-aware (PA, LNS start), EDF, cost; SA (1000n move '
                       'evaluations, from PA), multistart LS and GRASP (same budget), uniform sampling (1000n samples)',
            pipeline='TA-QAOA: LP relaxation -> lp_pa candidates (PA anchor + 2 largest-LP-mass options, k=3) -> '
                     'domain-wall 2-local QUBO per block (Q=16) -> LNS (2 passes, D*) with QAOA block solver -> '
                     'incumbent retention (only feasible strictly improving block solutions are accepted)',
            block_solvers='exact (choice-table argmin / block MILP), argmin2l (ideal 2-local QUBO optimiser), LR-QAOA '
                          '(p=4, delta=1.0, 256 shots), standard QAOA (X mixer, mean objective, p=2, COBYLA, 40 '
                          'evaluations x 256 shots), warm-start QAOA (eps=0.1, same trainer), uniform (p=0); each raw '
                          'and + C1 refinement (repair + 1-move descent); LR-QAOA also on the exact (high-order) '
                          'representation',
            decompositions='base (C1 partition), dual (LP-dual coupling), lpsel (LP-disagreement seeds), ovl '
                           '(overlapping windows), cd (conflict-directed); 2 and 4 passes; Q in {8,16,24} for base and D*'),
        reference=('gap to the optimum when MILP or CP-SAT proves optimality (ref_type=optimum); otherwise gap to the '
                   'best known feasible cost (ref_type=best_known) and gap to the best certified bound reported'),
        metrics=['gap (%)', 'wall time (s) / time to solution', 'tasks served, dropped, deadline violations (late or '
                 'dropped), critical violations', 'mean latency (s)', 'UAV energy (J)', 'edge/link/cellular/local/battery '
                 'utilisation', 'qubits and logical two-qubit gates per layer (2-local QUBO and exact PUBO via '
                 'Walsh-Hadamard)', 'training cost (circuit evaluations, shots)', 'gap before and after refinement',
                 'p(block optimum) of LR-QAOA vs uniform'],
        loss_decomposition=dict(
            chain='F* -> R_sel (joint restricted optimum, lp_pa k=3) -> LNS exact (D) -> LNS argmin2l (D) -> LNS QAOA '
                  'raw (D) -> LNS QAOA + ref (D); components in percentage points of F*',
            selection='R_sel - F* (alternative selection)', decomposition='LNS exact(D) - R_sel',
            representation='LNS argmin2l(D) - LNS exact(D): loss of an ideal optimiser of the 2-local QUBO (second-order '
                           'inclusion-exclusion of the capacity/energy overflow) w.r.t. the exact constraints; '
                           'identically 0 on C1 (capacity one) by construction',
            algorithm='LNS QAOA raw(D) - LNS argmin2l(D) (can be negative: samples are post-checked for true feasibility)',
            noise='NOT evaluated: at Q=16 a density-matrix simulation is outside the memory budget (>10 qubits) and '
                  'C1 showed that 8-qubit blocks are sampling-saturated (no statistical power)',
            refinement='LNS QAOA+ref(D) - LNS QAOA raw(D) (negative = gain of the classical refinement; never credited '
                       'to QAOA)', paired='all runs of one decomposition share the partition RNG; raw/+ref share samples '
                       'until trajectories diverge'),
        hypotheses_and_tests=dict(
            statistics='unit = instance; bootstrap 95% CI (10 000); paired two-sided Wilcoxon; Holm within family',
            primary=['H1 D* vs base (exact oracle), ext and C1; H1b equal block budget D* x2 vs base x4',
                     'H2 representation: argmin2l vs exact (D*), ext',
                     'H3 algorithm: LR raw vs argmin2l; LR raw vs uniform raw; LR+ref vs uniform+ref; standard raw vs '
                     'LR raw; warm raw vs LR raw (all D*, ext)',
                     'H4 hybrid vs classical: TA-QAOA (LR+ref, D*) vs SA, vs PA greedy, vs exact-oracle LNS (ext); vs SA (C1)'],
            exploratory='same key comparisons per level, size and contention (Holm within the exploratory family); '
                        'Spearman trends of (TA-QAOA - SA) gap vs n, rho and ladder level; sensitivity without the '
                        'six explored C1 instances',
            decision_rules=dict(
                improved_lns_reduces_bottleneck='H1 Holm p<0.05 with negative mean difference (ext); reported also at '
                                                'equal block budget (H1b) and as a fraction of the base decomposition loss',
                qaoa_adds_value='LR raw < uniform raw AND LR+ref < uniform+ref, both Holm p<0.05; otherwise gains are '
                                'attributed to sampling + classical refinement',
                hybrid_competitive_in_regime='TA-QAOA gap not significantly worse than SA (Holm) in that regime; MILP/CP-'
                                             'SAT remain the reference'),
        ),
        code_sha256={f: sha(HERE / f) for f in OWN},
        imported_sha256={f: sha(REPO / f) for f in IMPORTED},
        environment=dict(python=sys.version.split()[0], threads='OMP/OPENBLAS/MKL/RAYON = 1', workers=4,
                         note='no IBM Quantum access, no credential files'),
    )
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(pre, indent=1, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, out)
    print('written', out.name, pre['created_utc'], len(specs), 'eval instances')


if __name__ == '__main__':
    main()
