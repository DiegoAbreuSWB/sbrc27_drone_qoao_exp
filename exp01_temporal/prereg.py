"""Write exp01_temporal/preregistration.json (refuses to overwrite). Run BEFORE any validation trajectory.

    python exp01_temporal/prereg.py
"""
import copy
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp01_core as C  # noqa: E402
import exp01_scenarios as S  # noqa: E402
import hpc_module as H  # noqa: E402
from profiles import PROFILES  # noqa: E402

SMOKE_DECLARATION = HERE / 'smoke_declaration.json'


def main():
    out = HERE / 'preregistration.json'
    if out.exists():
        raise SystemExit('preregistration.json already exists (frozen); not overwriting')
    std = copy.deepcopy(PROFILES['standard'])
    tasks = H.list_tasks(std)
    seeds = {}
    for t in tasks:
        key = f"{t['stage']}/{t['role']}/{t['problem']}"
        seeds.setdefault(key, []).append(dict(scenario=t['scenario'], family=t['family'], seed=t['seed'], task_id=t['task_id']))
    doc = dict(
        experiment='EXP-01 (HPC-01): temporal adaptation of QAOA parameters in dynamic UAV networks (SBRC 2027, C2)',
        frozen_utc=datetime.now(timezone.utc).isoformat(),
        labels='[SIM-ID] ideal statevector simulation (QAOA policies, shot-based non-circular training); '
               '[CLÁSS] classical references. No noisy simulation [SIM-R] and no hardware in this experiment.',
        problems={'channels': '8-link two-channel reconfiguration QUBO (uav_channel_reconfiguration/model.py), 4 geometry '
                              'families; 8 qubits (6-8 in S7)',
                  'offloading': '8-task temporal offloading QUBO built on complexity_study/models.coupled_instance(8, seed) '
                                'with time-varying option costs/durations (exp01_scenarios.py); 8 qubits (6-8 in S7)'},
        windows=dict(count=20, seconds=S.DT_S, event_windows=list(S.EVENTS)),
        scenarios={k: S.scenario_params(k) for k in S.SCENARIOS},
        extended_intensity_variants={k: S.scenario_params(k) for k in S.VARIANTS},
        offloading_constants=S.OFF,
        operating_state='Paired open-loop design (as C2): the operating assignment of window t+1 is the classical '
                        'incumbent + 1-flip local search of window t, identical for every policy, so all policies see the '
                        'same QUBO sequence; switching (channels) / migration (offloading) costs are w.r.t. that assignment.',
        qaoa=dict(depth=C.DEPTH, shots_per_evaluation=C.SHOTS, full_training_evaluations=C.B_FULL,
                  partial_training_evaluations=C.B_PARTIAL, optimizer='COBYLA with restarts (qaoa_core.train), objective '
                  '= sample mean of the cost; FULL starts = {LR-QAOA schedule, ramp, random} with fresh re-evaluation for '
                  'selection; PARTIAL = 20 evaluations from the current angles; FULL results cached per (window, ansatz) and '
                  'shared by every policy that retrains fully', ansatze=list(C.ANSATZ),
                  lr_qaoa='linear ramp, (Delta_gamma, Delta_beta) by qaoa_core.variants.select_lr_delta (shot-based grid '
                          'search) on fixed DEV problems: windows {0, 10} of DEV trajectory k=0 of each scenario S0-S6 '
                          '(deterministic, recomputed identically inside every task)'),
        policies={'always': 'full retrain every window', 'frozen': 'train at window 0, reuse',
                  'periodic5': 'full retrain every 5 windows', 'drift20pct': 'full retrain when D_frob(Q_t, Q_ref) >= 0.20 '
                  '(fixed, uncalibrated threshold)', 'partial': 'partial update every window',
                  'ta_<indicator>': 'TA-QAOA: reuse / partial / full by thresholds tau1 < tau2 on the indicator vs the QUBO '
                                    'at the last parameter update (all 7 indicators run in validation)',
                  'ta_qaoa': 'PRIMARY = ta_<chosen indicator> of each problem', 'lr_qaoa': 'training-free LR-QAOA',
                  'p0': 'no evolution (initial state only: |+> or warm-start product state)',
                  'classical': 'exact enumeration per window; incumbent (A0); incumbent + 1-flip local search'},
        candidate_indicators={
            'frob': '||Q_t - Q_ref||_F / ||Q_ref||_F (C2 indicator; Q = diag(linear) + quadratic/2, symmetric, 8x8 embedding)',
            'frob_scaled': 'same on Q / max|coefficient| (the normalisation used by the QAOA phase separator)',
            'linear': 'relative L2 change of the linear terms', 'quadratic': 'relative Frobenius change of the couplings',
            'structural': 'Jaccard distance of the signed supports {(i, j, sign q_ij)}',
            'degradation': 'relative 1-flip local-search improvement of the reference incumbent under Q_t',
            'operational': 'RMS change (dB) of the operational inputs: channels = received-power matrix (dB) + 10log10 '
                           'priority + 10log10 payload factor (unavailable/inactive -30 dB); offloading = drone->edge SNR (dB, '
                           'outage -30 dB) + 10log10 demand + 10log10 capacity factor'},
        calibration_rule=H.RULE,
        primary_metric='per-shot P(within 5% of the window optimum), raw distribution (p_quality5), mean over the 20 '
                       'windows of each VALIDATION trajectory; unit = trajectory; per problem and ansatz; confirmatory set = '
                       'validation trajectories of S0-S6 pooled',
        secondary_metrics=['circuit evaluations, shots (training + 256 decision shots/window), training and decision wall '
                           'time', 'counts of full / partial / reuse actions', 'p_quality5 after the common 1-flip refinement',
                           'p_opt (raw / refined)', 'feasibility probability (offloading)', 'normalised expected energy',
                           'expected best-of-256 gap (raw / refined)', 'realised 256-shot decision gap',
                           'operational: channels expected deadline / critical-deadline success and sum rate; offloading '
                           'expected deadline-hit rate, edge fraction, schedule cost given feasibility',
                           'classical: gap, within-5%, feasibility, deadline of exact / incumbent / incumbent+LS'],
        hypotheses={
            'H1_primary_noninferiority': 'ta_qaoa is non-inferior to always on the primary metric: lower bound of the '
                                         'percentile-bootstrap 95% CI (10000 resamples) of mean(ta - always) > -0.10 x '
                                         'mean(always); 4 tests (2 problems x 2 ansatze), confirmatory pooled S0-S6.',
            'H2_efficiency': 'ta_qaoa uses fewer circuit evaluations than always (paired Wilcoxon, Holm).',
            'H3_vs_lr': 'Q4: ta_qaoa vs lr_qaoa on the primary metric, two-sided paired Wilcoxon (Holm); no direction assumed.',
            'H4_frozen_sufficiency': 'Q1/Q6: the loss of frozen vs always grows with the change intensity (S0 < S1 < S2; '
                                     'event scenarios) - per-scenario paired tests (Holm across scenarios) and the binned '
                                     'relation between realised reuse loss and indicator / operational intensity (descriptive).',
            'H5_indicator': 'Q2: the chosen indicator has positive Spearman correlation with the realised reuse loss on '
                            'VALIDATION pairs (trajectory-cluster bootstrap 95% CI > 0); comparison with frob reported; '
                            'policy-level comparison of ta_<indicator> variants reported (secondary).',
            'H6_quantum_value': 'ta_qaoa vs p0 on the primary metric (Wilcoxon, Holm); after refinement reported descriptively.',
            'H7_exercise': 'Descriptive: counts of full / partial / reuse decisions of ta_qaoa (whether the adaptive mechanism '
                           'is exercised); thresholds reported even if infinite.'},
        tests='Paired by trajectory. Wilcoxon signed-rank two-sided (zero_method=wilcox) via qaoa_core.stats.paired_test; '
              'Holm within each (problem, ansatz, metric) family over the comparisons ta_qaoa vs {always, frozen, periodic5, '
              'drift20pct, partial, lr_qaoa, p0, ta_<other indicators>}; per-scenario tests are secondary (Holm within '
              'problem x ansatz x scenario x metric). Bootstrap: percentile, 10000 resamples, seed 20261214.',
        exploratory='S7 (dimension change) analysed separately, never used for calibration or the confirmatory tests.',
        seeds=dict(rule='channels: 70,000,000 + 1,000,000*split + 10,000*scenario + 1,000*family + k; offloading: '
                        '80,000,000 + 1,000,000*split + 10,000*scenario + k; split dev=1, val=2',
                   standard_profile=seeds),
        profiles=PROFILES,
        smoke_runs=json.loads(SMOKE_DECLARATION.read_text(encoding='utf-8')) if SMOKE_DECLARATION.exists() else None,
        code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))},
        deviations_policy='Any change after this file is frozen is reported as a deviation in REPORT.md with its reason.')
    out.write_text(json.dumps(doc, indent=1, default=str), encoding='utf-8')
    print('preregistration written', doc['frozen_utc'])


if __name__ == '__main__':
    main()
