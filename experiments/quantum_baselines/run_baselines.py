"""T06 + T15 benchmark: non-circular (shot-trained) QAOA and quantum state-of-the-art
baselines on SBRC-owned instances. Ideal simulation only [SIM-ID]; no IBM access.

Usage (from the repository root, venv python):
    python experiments/quantum_baselines/run_baselines.py --write-prereg        # freeze plan (before full)
    python experiments/quantum_baselines/run_baselines.py --smoke --workers 2
    python experiments/quantum_baselines/run_baselines.py --full  --workers 2    # resumable
    python experiments/quantum_baselines/run_baselines.py --full  --analyze-only

Instances (SBRC only; no IJNM material):
  * the 20 instances of effectiveness_study/results/hardware/plan.json (10 offloading n=8
    coupled_v2 blocks, 10 channel n=6 spread/clustered), decoded with hardware.decode;
  * new channel instances n=10, 12 from uav_channel_reconfiguration/model.py scenarios
    (4 geometries; seeds 98100xx), built exactly as the plan builds its channel cases;
  * separate TRAINING instances (never evaluated): channels seeds 98200xx, offloading
    coupled_v2 n=8 seeds 98308xx. Used only for LR-QAOA slope selection and angle transfer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from qaoa_core.problem import Problem  # noqa: E402
from qaoa_core.sim import simulator_for  # noqa: E402
from qaoa_core.train import TrainConfig, make_starts  # noqa: E402
from qaoa_core.variants import (run_variant, select_lr_delta, transfer_median, rqaoa, lr_angles,  # noqa: E402
                                DEFAULT_LR_GRID_GAMMA, DEFAULT_LR_GRID_BETA)
from qaoa_core.reference import train_exact_expectation, exact_correlations, make_exact_rqaoa_trainer  # noqa: E402
from qaoa_core.metrics import evaluate_distribution, uniform_equal_shot_success  # noqa: E402
from qaoa_core import provenance as prov  # noqa: E402

TRACK = 981
GEOMETRIES = ['spread', 'clustered', 'corridor', 'crossing']
ARM_CODES = {'EXH_std': 1, 'SHOT_std': 2, 'SPSA_std': 3, 'CVAR10_std': 4, 'CVAR25_std': 5, 'EXH_warm': 6,
             'SHOT_warm': 7, 'SHOT_std_s64': 8, 'SHOT_std_s1024': 9, 'RQAOA_shot': 10, 'RQAOA_exh': 11,
             'TRAIN_std': 12, 'TRAIN_warm': 13, 'LR': 14}
MIXER_CODE = {'x': 1, 'warm': 2}

# --------------------------------------------------------------------------- design
DESIGN = {
    'full': dict(depths=[1, 2, 3], lr_extra_depths=[5, 10, 20], replicates=3, shots=256, budget=120,
                 starts=3, sens_shots=[64, 1024], sens_depth=2, test_seeds_per_geometry=4,
                 train_seeds_per_family=3, offloading_train_seeds=4, rqaoa_nc=3, rqaoa_budget=20,
                 rqaoa_corr_shots=1024, lr_grid_gamma=list(DEFAULT_LR_GRID_GAMMA),
                 lr_grid_beta=list(DEFAULT_LR_GRID_BETA), lr_shots=256, budgets_N=[16, 64, 256]),
    'smoke': dict(depths=[1, 2], lr_extra_depths=[5], replicates=1, shots=128, budget=40, starts=2,
                  sens_shots=[64], sens_depth=2, test_seeds_per_geometry=1, train_seeds_per_family=2,
                  offloading_train_seeds=2, rqaoa_nc=3, rqaoa_budget=12, rqaoa_corr_shots=256,
                  lr_grid_gamma=[0.1, 0.5, 1.5, 4.0], lr_grid_beta=[-0.8, -0.3, 0.3, 0.8], lr_shots=128,
                  budgets_N=[16, 64, 256]),
}

ANALYSIS_PLAN = {
    'unit': 'instance (mean over training replicates of the stochastic arms)',
    'test': 'two-sided Wilcoxon signed-rank (scipy, zero_method=wilcox); Holm within each family; '
            'bootstrap 95% CI of the mean paired difference (10000 resamples, percentile); '
            'matched-pairs rank-biserial; wins/ties/losses',
    'classes': {'offloading': 'plan offloading n=8 (10 instances)',
                'channels': 'plan channels n=6 (10) + new channels n=10 (16) + n=12 (16)'},
    'primary': {
        'metric': 'p_5pct', 'refinement': 'raw', 'depth': 2,
        'comparisons': [['SHOT_std', 'EXH_std'], ['SHOT_warm', 'EXH_warm'], ['CVAR10_std', 'SHOT_std'],
                        ['LR_std', 'SHOT_std'], ['TR_std', 'SHOT_std']],
        'family_size': 10,
        'non_inferiority': 'SHOT_x is declared non-inferior to EXH_x if the bootstrap CI lower bound of '
                           'mean(SHOT-EXH) > -0.2*mean(EXH) (20% relative margin), reported regardless of p',
    },
    'secondary': {
        'S1_controls': 'SHOT_std vs U0 and SHOT_warm vs W0, p in {1,2,3}, raw and local, metric p_5pct',
        'S2_other_depths': 'the 5 primary comparisons at p=1 and p=3 (p_5pct raw)',
        'S3_other_metrics': 'the 5 primary comparisons at p=2 with p_opt, approx_ratio_feasible, '
                            'bestof64_p_5pct (raw) and p_5pct after local refinement',
        'S4_optimizers_budgets': 'p=2 p_5pct raw: SPSA_std vs SHOT_std, CVAR25_std vs SHOT_std, CVAR10_std vs '
                                 'CVAR25_std, SHOT_std_s64 vs SHOT_std, SHOT_std_s1024 vs SHOT_std, TR_warm vs '
                                 'SHOT_warm, LR_std vs EXH_std, TR_std vs EXH_std',
        'S5_rqaoa': 'channels only: final gap% of RQAOA_shot vs RQAOA_exh; RQAOA_shot gap% vs SHOT_std p=1 '
                    'bestof256_expected_gap_pct (raw); RQAOA_shot gap% vs U0 bestof256_expected_gap_pct',
        'S6_lr_depth (exploratory)': 'LR_std p in {5,10,20} vs LR_std p=3 and vs SHOT_std p=3, p_5pct raw',
    },
    'hypotheses': {
        'H1': '[HIP] shot-trained standard QAOA loses some p_5pct relative to the circular exhaustive-trained '
              'reference with the same starts/budget; direction expected SHOT <= EXH, magnitude unknown',
        'H2': '[HIP] same for warm-start QAOA',
        'H3': '[HIP] CVaR(alpha=0.1) training increases p_5pct over mean-objective training (Barkoutsos 2020)',
        'H4': '[HIP] training-free LR-QAOA (slopes from training instances) is comparable to per-instance shot '
              'training at p<=3; no direction pre-specified',
        'H5': '[HIP] median-angle transfer from training instances is comparable to per-instance shot training; '
              'direction expected TR <= SHOT',
        'H6': '[HIP, prior evidence AP/A1-A2] QAOA beats its p=0 control on raw metrics but not after the common '
              'local refinement',
        'H7': '[HIP] at n<=12 the training shot budget (30720 shots) alone is enough for uniform sampling to '
              'contain the optimum with high probability; reported as a structural caveat',
    },
    'metrics': ['p_opt', 'p_5pct', 'p_feasible', 'approx_ratio', 'approx_ratio_feasible',
                'expected_gap_feasible_pct', 'bestofN_{p_opt,p_5pct,p_feasible,expected_gap_pct} N in {16,64,256}',
                'all of the above after model.local_refinement_map', 'training evaluations, shots (this depth '
                'and cumulative), training wall time, best cost seen in training shots'],
    'labels': '[SIM-ID] for every number; EXH_* and PLAN_* and RQAOA_exh are CIRCULAR references',
}

ARMS_DOC = {
    'U0': 'uniform |+>^n, p=0 control', 'W0': 'warm product state, p=0 control (eps=0.1)',
    'EXH_std': 'CIRCULAR reference: COBYLA on exact expectation, same starts/budget as SHOT_std',
    'EXH_warm': 'CIRCULAR reference for warm-start QAOA',
    'PLAN_std': 'CIRCULAR old reference: angles frozen in hardware/plan.json (p=1,2; plan instances only)',
    'PLAN_warm': 'CIRCULAR old reference (warm) from hardware/plan.json',
    'SHOT_std': 'standard QAOA, COBYLA, sample-mean objective, 256 shots/eval, 120 evals per depth',
    'SPSA_std': 'standard QAOA, SPSA (calibrated), sample-mean objective, same budget',
    'SHOT_warm': 'warm-start QAOA (Egger, eps=0.1, rotated mixer), COBYLA, sample mean',
    'CVAR10_std': 'CVaR-QAOA alpha=0.10, COBYLA', 'CVAR25_std': 'CVaR-QAOA alpha=0.25, COBYLA',
    'SHOT_std_s64': 'SHOT_std with 64 shots/eval (p=2 only)', 'SHOT_std_s1024': 'SHOT_std with 1024 shots/eval',
    'LR_std': 'LR-QAOA, training-free; (Delta_gamma, Delta_beta) per family and p from training instances',
    'TR_std': 'median canonicalized SHOT_std angles of the family training instances',
    'TR_warm': 'median canonicalized SHOT_warm angles of the family training instances',
    'RQAOA_shot': 'RQAOA, p=1, shot-trained (20 evals x 256 shots per step) + 1024-shot correlations, n_c=3',
    'RQAOA_exh': 'CIRCULAR RQAOA reference: exact p=1 expectation training + exact correlations, n_c=3',
}


def seed_of(*ints):
    return int(np.random.SeedSequence([int(i) for i in ints]).generate_state(1, dtype=np.uint64)[0] >> 1)


# --------------------------------------------------------------------------- instance construction (main proc)
def _serialize(P: Problem, meta):
    return {'name': P.name, 'linear': P.linear.tolist(), 'quadratic': [[i, j, v] for (i, j), v in P.quadratic.items()],
            'constant': P.constant, 'previous': None if P.previous is None else P.previous.tolist(),
            'valid': None if P.valid is None else np.flatnonzero(P.valid).tolist(), 'meta': meta}


def _deserialize(d) -> Problem:
    n = len(d['linear'])
    valid = None
    if d['valid'] is not None:
        valid = np.zeros(1 << n, bool)
        valid[d['valid']] = True
    return Problem(np.array(d['linear']), {(i, j): v for i, j, v in d['quadratic']}, d['constant'], name=d['name'],
                   previous=None if d['previous'] is None else np.array(d['previous']), valid=valid, meta=d['meta'])


def channel_case(ch, family, n, seed):
    data = ch.scenario(family, n, seed)
    train_m = ch.build_model(data, 0, np.arange(n) % 2)
    previous, _ = ch.local_search(train_m, np.arange(n) % 2)
    return ch.build_model(data, 1, previous)


def build_instances(mode):
    from qaoa_core import legacy
    d = DESIGN[mode]
    ch = legacy.channel_model()
    hw = legacy.hardware()
    plan = hw.load(hw.H / 'plan.json')
    cases = {c['instance']: c for c in hw.load(hw.H / 'cases.json')}
    by_inst = {}
    for r in plan:
        by_inst.setdefault(r['instance'], []).append(r)
    test = []
    for name in sorted(by_inst):
        rows = by_inst[name]
        r0 = rows[0]
        m = hw.decode(r0)
        if r0['problem'] == 'offloading':
            valid = np.asarray(hw.feasibility_mask(r0['payload']), bool)
            family = 'offloading_n8'
        else:
            valid = None
            family = f"ch_{r0['family']}_n6"
        P = Problem.from_model(m, name=name, valid=valid)
        e = P.energies()
        opt = float(e[P.feasible_mask()].min())
        assert abs(opt - cases[name]['optimum']) < 1e-9, name
        for r in rows:   # the warm rows of the plan start from m.previous
            if r['ansatz'] == 'warm':
                assert np.array_equal(np.array(r['start']), P.previous)
        plan_angles = {f"{r['ansatz']}_p{r['depth']}": [r['gammas'], r['betas'], r['training_evaluations']]
                       for r in rows if r['depth'] > 0}
        test.append(_serialize(P, dict(problem=r0['problem'], family=family, n=P.n, seed=int(r0['seed']),
                                       source='effectiveness_study/results/hardware/plan.json', plan_angles=plan_angles,
                                       problem_code=1 if r0['problem'] == 'offloading' else 2)))
    k_test = d['test_seeds_per_geometry']
    for n in (10, 12):
        for fi, g in enumerate(GEOMETRIES):
            for k in range(k_test):
                seed = 9810000 + fi * 1000 + n * 10 + k
                P = Problem.from_model(channel_case(ch, g, n, seed), name=f'channels_{g}_{n}_{seed}')
                test.append(_serialize(P, dict(problem='channels', family=f'ch_{g}_n{n}', n=n, seed=seed,
                                               source='uav_channel_reconfiguration/model.py scenario (new seed)',
                                               plan_angles={}, problem_code=3)))
    train = []
    kt = d['train_seeds_per_family']
    for n, geoms in ((6, GEOMETRIES[:2]), (10, GEOMETRIES), (12, GEOMETRIES)):
        for g in geoms:
            fi = GEOMETRIES.index(g)
            for k in range(kt):
                seed = 9820000 + fi * 1000 + n * 10 + k
                P = Problem.from_model(channel_case(ch, g, n, seed), name=f'train_channels_{g}_{n}_{seed}')
                train.append(_serialize(P, dict(problem='channels', family=f'ch_{g}_n{n}', n=n, seed=seed,
                                                role='training', problem_code=4)))
    camp = sys.modules['campaign']
    for k in range(d['offloading_train_seeds']):
        seed = 9830800 + k
        payload, _ = hw.off.coupled_instance(8, seed)
        P = Problem.from_model(camp.payload_model(payload), name=f'train_offloading_8_{seed}')
        train.append(_serialize(P, dict(problem='offloading', family='offloading_n8', n=8, seed=seed,
                                        role='training', problem_code=5)))
    if mode == 'smoke':
        keep = {'offloading_8_9600800', 'offloading_8_9600801', 'channels_spread_6_9600600',
                'channels_clustered_6_9601600', 'channels_spread_10_9810100', 'channels_clustered_12_9811120'}
        test = [t for t in test if t['name'] in keep]
        fams = {t['meta']['family'] for t in test}
        train = [t for t in train if t['meta']['family'] in fams]
    return test, train


# --------------------------------------------------------------------------- family stage (training instances)
def _starts_for(depth, rng, lower, nstarts):
    if depth == 1:
        spec = ['ramp'] + ['random'] * (nstarts - 1)
    else:
        spec = ['interp', 'ramp'] + ['random'] * (nstarts - 2)
    labels = [s if not (s == 'interp' and lower is None) else 'ramp' for s in spec]
    return make_starts(spec, depth, rng, lower=lower), labels


def run_family(args):
    family, train_descs, mode, outdir, fam_index = args
    out = Path(outdir) / 'families' / f'{family}.json'
    if out.exists():
        return family, 'cached'
    d = DESIGN[mode]
    t0 = time.perf_counter()
    probs = [_deserialize(x) for x in train_descs]
    res = {'family': family, 'training_instances': [p.name for p in probs], 'lr': {}, 'transfer': {}, 'train_runs': []}
    for p in sorted(set(d['depths']) | set(d['lr_extra_depths'])):
        res['lr'][str(p)] = select_lr_delta(probs, p, seed_of(TRACK, 7, fam_index, p, ARM_CODES['LR']),
                                            shots=d['lr_shots'], grid_gamma=d['lr_grid_gamma'],
                                            grid_beta=d['lr_grid_beta'])
    for arm, variant, mixer in (('TRAIN_std', 'standard', 'x'), ('TRAIN_warm', 'warm', 'warm')):
        angles = {p: [] for p in d['depths']}
        for ti, P in enumerate(probs):
            lower = None
            for p in d['depths']:
                rng = np.random.default_rng(seed_of(TRACK, 8, fam_index, ti, p, MIXER_CODE[mixer]))
                starts, labels = _starts_for(p, rng, lower, d['starts'])
                r = run_variant(P, variant, p, starts, seed_of(TRACK, 9, fam_index, ti, p, ARM_CODES[arm]),
                                shots=d['shots'], max_evaluations=d['budget'], start_labels=labels)
                lower = (r.gammas, r.betas)
                angles[p].append((r.gammas, r.betas))
                res['train_runs'].append({'arm': arm, 'instance': P.name, 'p': p, 'gammas': r.gammas, 'betas': r.betas,
                                          'evaluations': r.evaluations, 'shots': r.shots, 'wall_s': r.wall_s})
        res['transfer'][arm] = {}
        for p in d['depths']:
            g, b = transfer_median(angles[p], mixer)
            res['transfer'][arm][str(p)] = {'gammas': g.tolist(), 'betas': b.tolist()}
    res['wall_s'] = time.perf_counter() - t0
    res['offline_cost'] = {
        'lr_evaluations': int(sum(v['evaluations'] for v in res['lr'].values())),
        'lr_shots': int(sum(v['shots'] for v in res['lr'].values())),
        'transfer_evaluations': int(sum(r['evaluations'] for r in res['train_runs'])),
        'transfer_shots': int(sum(r['shots'] for r in res['train_runs']))}
    prov.write_json(out, res)
    return family, 'done'


# --------------------------------------------------------------------------- test stage
def _metrics_rows(base, probs, e, valid, ref, rmap, budgets):
    rows = []
    for label, rf in (('raw', None), ('local', rmap)):
        m = evaluate_distribution(probs, e, valid, ref, refine_map=rf, budgets=budgets)
        rows.append(dict(base, refinement=label, **m))
    return rows


def run_instance(args):
    desc, mode, outdir, fam_params = args
    out = Path(outdir) / 'instances' / f"{desc['name']}.json"
    if out.exists():
        return desc['name'], 'cached'
    from qaoa_core.legacy import local_refinement_map
    d = DESIGN[mode]
    t_inst = time.perf_counter()
    P = _deserialize(desc)
    meta = P.meta
    e = P.energies()
    valid = P.feasible_mask()
    ref = float(e[valid].min())
    rmap = local_refinement_map(e, P.n)
    budgets = d['budgets_N']
    sims = {'x': simulator_for(P, 'x'), 'warm': simulator_for(P, 'warm')}
    pc, iseed = meta['problem_code'], meta['seed']
    common = dict(instance=P.name, problem=meta['problem'], family=meta['family'], n=P.n, label='[SIM-ID]')
    rows = []

    def add(arm, p, rep, probs, circular, extra):
        base = dict(common, arm=arm, p=p, replicate=rep, circular=circular, **extra)
        rows.extend(_metrics_rows(base, probs, e, valid, ref, rmap, budgets))

    # controls
    add('U0', 0, 0, sims['x'].probabilities([], []), False, dict(train_evaluations=0, train_shots=0))
    add('W0', 0, 0, sims['warm'].probabilities([], []), False, dict(train_evaluations=0, train_shots=0))

    def train_extra(r, cum_e, cum_s, mixer):
        sim = sims[mixer]
        pr = sim.probabilities(r.gammas, r.betas)
        best_seen = r.best_sample_cost
        return pr, dict(train_evaluations=r.evaluations, train_shots=r.shots, train_evaluations_cum=cum_e,
                        train_shots_cum=cum_s, train_wall_s=r.wall_s, objective_estimate=r.estimate,
                        exact_expectation=float(pr @ e),
                        best_seen_gap_pct=(100 * (best_seen - ref) / abs(ref)) if np.isfinite(best_seen) else None,
                        opt_seen_in_training=(bool(best_seen <= ref + 1e-7 and valid[r.best_sample_index])
                                              if np.isfinite(best_seen) else None),
                        gammas=json.dumps(r.gammas), betas=json.dumps(r.betas),
                        selected_start=r.config.get('selected_start'))

    stochastic = [('EXH_std', 'standard', 'x', 'cobyla', 'exh'), ('SHOT_std', 'standard', 'x', 'cobyla', 'shot'),
                  ('SPSA_std', 'standard', 'x', 'spsa', 'shot'), ('CVAR10_std', 'cvar10', 'x', 'cobyla', 'shot'),
                  ('CVAR25_std', 'cvar25', 'x', 'cobyla', 'shot'), ('EXH_warm', 'warm', 'warm', 'cobyla', 'exh'),
                  ('SHOT_warm', 'warm', 'warm', 'cobyla', 'shot')]
    for rep in range(d['replicates']):
        lower = {a[0]: None for a in stochastic}
        cum = {a[0]: [0, 0] for a in stochastic}
        for p in d['depths']:
            for arm, variant, mixer, opt, kind in stochastic:
                rng = np.random.default_rng(seed_of(TRACK, 1, pc, iseed, rep, p, MIXER_CODE[mixer]))
                starts, labels = _starts_for(p, rng, lower[arm], d['starts'])
                tseed = seed_of(TRACK, 2, pc, iseed, rep, p, ARM_CODES[arm])
                if kind == 'exh':
                    cfg = TrainConfig(depth=p, max_evaluations=d['budget'])
                    r = train_exact_expectation(P, cfg, starts, mixer=mixer, start_labels=labels)
                else:
                    r = run_variant(P, variant, p, starts, tseed, shots=d['shots'], max_evaluations=d['budget'],
                                    optimizer=opt, start_labels=labels)
                lower[arm] = (r.gammas, r.betas)
                cum[arm][0] += r.evaluations
                cum[arm][1] += r.shots
                pr, extra = train_extra(r, cum[arm][0], cum[arm][1], mixer)
                add(arm, p, rep, pr, kind == 'exh', extra)
        # sensitivity to shots per evaluation (same starts as SHOT_std at this depth and replicate)
        for s in d['sens_shots']:
            p = d['sens_depth']
            # rebuild the SHOT_std chain start for depth p from its depth p-1 result in this replicate
            prev_rows = [r for r in rows if r['arm'] == 'SHOT_std' and r['p'] == p - 1 and r['replicate'] == rep
                         and r['refinement'] == 'raw']
            lower_s = (json.loads(prev_rows[0]['gammas']), json.loads(prev_rows[0]['betas'])) if prev_rows else None
            rng = np.random.default_rng(seed_of(TRACK, 1, pc, iseed, rep, p, MIXER_CODE['x']))
            starts, labels = _starts_for(p, rng, lower_s, d['starts'])
            arm = f'SHOT_std_s{s}'
            r = run_variant(P, 'standard', p, starts, seed_of(TRACK, 2, pc, iseed, rep, p, ARM_CODES[arm]), shots=s,
                            max_evaluations=d['budget'], start_labels=labels)
            pr, extra = train_extra(r, None, None, 'x')
            add(arm, p, rep, pr, False, extra)
        if meta['problem'] == 'channels':
            for arm in ('RQAOA_shot', 'RQAOA_exh'):
                rs = seed_of(TRACK, 3, pc, iseed, rep, ARM_CODES[arm])
                if arm == 'RQAOA_shot':
                    rq = rqaoa(P, d['rqaoa_nc'], rs, shots=d['shots'], max_evaluations=d['rqaoa_budget'],
                               corr_shots=d['rqaoa_corr_shots'])
                else:
                    rq = rqaoa(P, d['rqaoa_nc'], rs, correlation_fn=exact_correlations,
                               train_fn=make_exact_rqaoa_trainer(d['rqaoa_budget']))
                delta = np.zeros(len(e))
                delta[int(sum(int(b) << q for q, b in enumerate(rq.bits)))] = 1.0
                add(arm, 1, rep, delta, arm == 'RQAOA_exh',
                    dict(train_evaluations=rq.evaluations, train_shots=rq.shots, train_wall_s=rq.wall_s,
                         rqaoa_gap_pct=100 * (rq.cost - ref) / abs(ref), rqaoa_steps=len(rq.steps),
                         classical_evaluations=rq.classical_evaluations))
    # deterministic arms
    fam = fam_params[meta['family']]
    for p in sorted(set(d['depths']) | set(d['lr_extra_depths'])):
        g, b = lr_angles(p, fam['lr'][str(p)])
        add('LR_std', p, 0, sims['x'].probabilities(g, b), False,
            dict(train_evaluations=0, train_shots=0, gammas=json.dumps(list(g)), betas=json.dumps(list(b)),
                 lr_delta_gamma=fam['lr'][str(p)]['delta_gamma'], lr_delta_beta=fam['lr'][str(p)]['delta_beta']))
    for arm, src, mixer in (('TR_std', 'TRAIN_std', 'x'), ('TR_warm', 'TRAIN_warm', 'warm')):
        for p in d['depths']:
            a = fam['transfer'][src][str(p)]
            add(arm, p, 0, sims[mixer].probabilities(a['gammas'], a['betas']), False,
                dict(train_evaluations=0, train_shots=0, gammas=json.dumps(a['gammas']), betas=json.dumps(a['betas'])))
    for key, (g, b, tev) in (meta.get('plan_angles') or {}).items():
        ansatz, pp = key.split('_p')
        mixer = 'warm' if ansatz == 'warm' else 'x'
        add('PLAN_warm' if mixer == 'warm' else 'PLAN_std', int(pp), 0, sims[mixer].probabilities(g, b), True,
            dict(train_evaluations=tev, train_shots=0, gammas=json.dumps(g), betas=json.dumps(b)))
    # structural control: uniform sampling with the same total shots as a trained arm
    n_states = len(e)
    n_opt = int(np.sum(valid & (e <= ref + 1e-7)))
    n_5 = int(np.sum(valid & (e <= ref + 0.05 * abs(ref) + 1e-7)))
    T = d['budget'] * d['shots']
    uniform_equal = {f'N{N}': {'p_opt': uniform_equal_shot_success(n_states, n_opt, T + N),
                               'p_5pct': uniform_equal_shot_success(n_states, n_5, T + N)} for N in budgets}
    result = {'instance': P.name, 'meta': {k: v for k, v in meta.items() if k != 'plan_angles'}, 'reference': ref,
              'n_states': n_states, 'n_feasible': int(valid.sum()), 'n_optimal_states': n_opt, 'n_within_5pct': n_5,
              'uniform_equal_shots': uniform_equal, 'training_shots_per_depth': T, 'rows': rows,
              'wall_s': time.perf_counter() - t_inst}
    prov.write_json(out, result)
    return P.name, 'done'


def _safe(fn):
    def wrapped(a):
        try:
            return fn(a)
        except Exception:  # noqa: BLE001
            return ('ERROR', traceback.format_exc())
    return wrapped


def _family_task(a):
    return _safe(run_family)(a)


def _instance_task(a):
    return _safe(run_instance)(a)


# --------------------------------------------------------------------------- driver
SCRIPT_FILES = [Path(__file__)] + sorted((REPO / 'qaoa_core').glob('*.py')) + [
    REPO / 'uav_channel_reconfiguration' / 'model.py', REPO / 'uav_channel_reconfiguration' / 'algorithms.py',
    REPO / 'effectiveness_study' / 'hardware.py', REPO / 'effectiveness_study' / 'campaign.py',
    REPO / 'complexity_study' / 'models.py', REPO / 'complexity_study' / 'simulate_coupled.py',
    REPO / 'effectiveness_study' / 'results' / 'hardware' / 'plan.json',
    REPO / 'effectiveness_study' / 'results' / 'hardware' / 'cases.json']

PREREG = HERE / 'preregistration.json'


def prereg_payload():
    return {'study': 'T06 non-circular QAOA training + T15 quantum SOTA baselines (track TA1)',
            'design': DESIGN['full'], 'analysis_plan': ANALYSIS_PLAN, 'arms': ARMS_DOC,
            'instances': {'test_plan': 'all 20 instances of effectiveness_study/results/hardware/plan.json',
                          'test_new_channels': 'n in {10,12} x 4 geometries x seeds 9810000+1000*g+10*n+k, k=0..3',
                          'training_channels': 'n=6 (spread, clustered), n=10/12 (4 geometries), seeds '
                                               '9820000+1000*g+10*n+k, k=0..2',
                          'training_offloading': 'coupled_v2 n=8 seeds 9830800..9830803',
                          'excluded': 'no IJNM material (no article_model instances, no tiny/small/medium/larger '
                                      'batteries, no Drones/data)'},
            'seeds': 'numpy SeedSequence([981, purpose, problem_code, instance_seed, replicate, depth, arm/mixer code]); '
                     'no hash()',
            'starting_points': 'p=1: [ramp(0.5,-0.5), random, random]; p>=2: [INTERP(own p-1), ramp, random]; '
                               'random gamma~U(0,2pi), beta~U(-pi/2,pi/2); shared by all arms of the same mixer, '
                               'instance, replicate and depth',
            'budget': '120 circuit evaluations per depth (3 starts x 39 + 3 fresh selection re-evaluations), '
                      '256 shots/evaluation = 30720 shots per depth; cumulative cost reported',
            'simulation': '[SIM-ID] exact statevector (qaoa_core.sim), metrics on exact output distributions'}


def write_prereg(force=False):
    payload = prereg_payload()
    if PREREG.exists() and not force:
        old = json.loads(PREREG.read_text(encoding='utf-8'))
        same = {k: v for k, v in old.items() if k not in ('created_utc', 'amendments', 'code_sha256')} == \
            json.loads(json.dumps(payload))
        print('preregistration exists; identical plan:', same)
        return same
    payload = dict(payload, created_utc=prov.utc_now(), amendments=[],
                   code_sha256=prov.code_hashes([p for p in SCRIPT_FILES if p.exists()]))
    prov.write_json(PREREG, payload)
    print('preregistration written', PREREG)
    return True


def amend_prereg(reason):
    """Record a dated amendment (reason + new plan) instead of silently editing the frozen plan."""
    old = json.loads(PREREG.read_text(encoding='utf-8'))
    payload = prereg_payload()
    changed = sorted(k for k in payload if json.loads(json.dumps(payload[k])) != old.get(k))
    amendments = old.get('amendments', []) + [{'utc': prov.utc_now(), 'reason': reason, 'changed_sections': changed,
                                               'previous_plan_sha256': prov.sha256_file(PREREG)}]
    prov.write_json(PREREG, dict(payload, created_utc=old['created_utc'], amendments=amendments,
                                 code_sha256=prov.code_hashes([p for p in SCRIPT_FILES if p.exists()])))
    print('amendment recorded:', changed)


def check_prereg():
    if not PREREG.exists():
        raise SystemExit('preregistration.json missing: run --write-prereg before --full')
    old = json.loads(PREREG.read_text(encoding='utf-8'))
    cur = json.loads(json.dumps(prereg_payload()))
    if {k: v for k, v in old.items() if k not in ('created_utc', 'amendments', 'code_sha256')} != cur:
        raise SystemExit('analysis plan in code differs from preregistration.json; record an amendment first')
    return prov.sha256_file(PREREG)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--smoke', action='store_true')
    g.add_argument('--full', action='store_true')
    g.add_argument('--write-prereg', action='store_true')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--amend', default=None, help='record a preregistration amendment with this reason')
    a = ap.parse_args()
    if a.write_prereg:
        write_prereg()
        return
    if a.amend:
        amend_prereg(a.amend)
        return
    mode = 'full' if a.full else 'smoke'
    outdir = Path(a.out) if a.out else HERE / 'results' / mode
    outdir.mkdir(parents=True, exist_ok=True)
    prereg_sha = check_prereg() if mode == 'full' else None
    if not a.analyze_only:
        if a.workers > 2:
            raise SystemExit('track limit: at most 2 worker processes')
        started = prov.utc_now()
        t0 = time.perf_counter()
        test, train = build_instances(mode)
        prov.write_json(outdir / 'instances_index.json',
                        {'test': [{'name': t['name'], **{k: v for k, v in t['meta'].items() if k != 'plan_angles'}}
                                  for t in test],
                         'training': [{'name': t['name'], **t['meta']} for t in train]})
        fams = sorted({t['meta']['family'] for t in test})
        fam_tasks = [(f, [t for t in train if t['meta']['family'] == f], mode, str(outdir), i)
                     for i, f in enumerate(fams)]
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        errors = []
        with ctx.Pool(a.workers) as pool:
            for res in pool.imap_unordered(_family_task, fam_tasks):
                print('family', res[0], res[1] if res[0] != 'ERROR' else '', flush=True)
                if res[0] == 'ERROR':
                    errors.append(res[1])
            if errors:
                raise SystemExit('\n'.join(errors))
            fam_params = {f: json.loads((outdir / 'families' / f'{f}.json').read_text(encoding='utf-8')) for f in fams}
            # largest instances first for better load balance
            order = sorted(test, key=lambda t: -len(t['linear']))
            tasks = [(t, mode, str(outdir), fam_params) for t in order]
            done = 0
            for res in pool.imap_unordered(_instance_task, tasks):
                done += 1
                if res[0] == 'ERROR':
                    errors.append(res[1])
                    print('ERROR', res[1], flush=True)
                else:
                    print(f'instance {done}/{len(tasks)}', res[0], res[1], f'{time.perf_counter() - t0:.0f}s', flush=True)
        if errors:
            raise SystemExit(f'{len(errors)} instance(s) failed')
        man_path = outdir / 'manifest.json'
        runs = json.loads(man_path.read_text(encoding='utf-8'))['runs'] if man_path.exists() else []
        runs.append({'start_utc': started, 'end_utc': prov.utc_now(), 'wall_s': time.perf_counter() - t0,
                     'args': vars(a), 'mode': mode, 'workers': a.workers})
        prov.write_json(man_path, {
            'track': 'TA1_qaoa_core', 'tasks': ['T06', 'T15'], 'mode': mode, 'label': '[SIM-ID]',
            'code_sha256': prov.code_hashes([p for p in SCRIPT_FILES if p.exists()]),
            'preregistration_sha256': prereg_sha, 'design': DESIGN[mode], 'packages': prov.package_versions(),
            'host': prov.host_info(), 'git': prov.git_head(), 'runs': runs,
            'seed_scheme': prereg_payload()['seeds'], 'n_test_instances': len(test), 'n_training_instances': len(train)})
    from qb_analyze import analyze   # noqa: E402  (same folder; unique name avoids legacy analyze.py)
    analyze(outdir, mode)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    main()
