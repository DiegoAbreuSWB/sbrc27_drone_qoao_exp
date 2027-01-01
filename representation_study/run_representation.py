"""T04 - offloading representation study (k alternatives, candidate generators, encodings, LNS).

Stages (each resumable: one JSON per instance and stage under results/<run>/<stage>/):
  oracle     full MILP, LP relaxation, GA/PA anchors, joint restricted optimum for every static
             generator x k, coverage, joint-encoding resource statistics, network metrics
  select     classical-only choice of the generator used in the QAOA stage (pre-registered rule)
  lns_exact  iterated block decomposition with the exact block oracle, 4 passes, for every
             generator x k x tasks-per-block implied by (encoding, qubit budget Q)
  calibrate  LR-QAOA ramp amplitude delta per encoding on DEV instances (shot-based CVaR)
  qaoa       end-to-end LNS (2 passes) with ideal sampled QAOA / controls, Q in {8,12,16,20}
  noise      Q = 8 blocks: LR-QAOA compiled on S5 (operable subset) + density-matrix noise
  compile    compiled two-qubit counts for representative blocks (opt. level 3, S5 target)
Usage:
  python run_representation.py --smoke            (DEV seeds only, reduced grid)
  python run_representation.py --full [--stages ...] [--workers 3]
"""
import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import candidates as cg  # noqa: E402
import qaoa_sim as qs  # noqa: E402
from instances import DEV_CASES, EVAL_CASES, Instance, gap_pct  # noqa: E402
from lns import SolverConfig, partition, run_lns  # noqa: E402
from metrics import network_metrics  # noqa: E402
from qubo_encodings import ENCODINGS, BlockProblem, EncodedBlock, bits_per_task  # noqa: E402

KS = (2, 3, 4)
QS = (8, 12, 16, 20)
ALL_GENS = cg.STATIC + cg.ITERATED
LR_P = 4
LR_GRID = (0.25, 0.5, 0.75, 1.0, 1.5)
TRAIN = dict(train_p=2, train_maxiter=40, train_shots=256, alpha=0.25)
SHOTS = 256
EXACT_PASSES = 4
QAOA_PASSES = 2
TRAIN_MAX_Q = 12
SOLVERS_Q = ('lr', 'uniform', 'randassign')
RESULTS = HERE / 'results'


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=_default), encoding='utf-8')
    tmp.replace(path)


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (tuple, set, frozenset)):
        return list(x)
    return str(x)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def tpb_for(enc, k, Q):
    return max(1, Q // bits_per_task(enc, k))


def seed_seq(inst, gen, k, tpb, tag=0):
    return np.random.SeedSequence([inst.seed, k, tpb, ALL_GENS.index(gen), tag, 9104])


def cand_fn_for(inst, gen, k):
    if gen in cg.STATIC:
        cand = cg.static_candidates(inst, gen, k)
        start = dict(inst.greedy_arrival) if gen == 'v2' else cg.anchor(inst, cg.parse(gen)[2])
        return start, (lambda cur, p: cand)
    G = cg.IteratedGenerator(inst, gen, k)
    return G.start(), (lambda cur, p: G.candidates(cur))


def assign_json(a):
    return {str(i): list(o) for i, o in sorted(a.items())}


# ============================================================================ stages
def stage_oracle(n, seed, out_dir, opts):
    inst = Instance(n, seed)
    t0 = time.perf_counter()
    full = inst.full_optimum
    F = full['cost']
    lp = inst.lp_relaxation
    rec = dict(instance=inst.name, n=n, seed=seed, full_cost=F, full_status=full['status'],
               full_runtime_s=full['runtime_s'], lp_objective=lp['objective'], lp_integral=lp['integral'],
               lp_max_fractionality=lp['max_fractionality'], lp_fractional_tasks=lp['fractional_tasks'],
               lp_gap_pct=gap_pct(F, lp['objective']) if lp['objective'] else None,
               options_per_task=float(np.mean([len(inst.options[i]) for i in range(n)])),
               anchors={}, restricted=[], metrics=[], joint_resources=[])
    rec['metrics'].append(dict(method='full_optimum', **network_metrics(inst, full['assignment'])))
    for name, a in (('greedy_arrival', inst.greedy_arrival), ('priority_aware', inst.priority_aware)):
        c = inst.schedule_cost(a)
        rec['anchors'][name] = dict(cost=c, gap_pct=gap_pct(c, F))
        rec['metrics'].append(dict(method=name, **network_metrics(inst, a)))
    for gen in cg.STATIC:
        for k in KS:
            if gen == 'v2' and k != 2:
                continue
            cand = cg.static_candidates(inst, gen, k)
            r = inst.restricted_optimum(cand)
            anchor = cand_fn_for(inst, gen, k)[0]
            cov = float(np.mean([full['assignment'][i] in cand[i] for i in range(n)]))
            row = dict(generator=gen, k=k, restricted_cost=r['cost'], gap_pct=gap_pct(r['cost'], F),
                       anchor_cost=inst.schedule_cost(anchor), anchor_gap_pct=gap_pct(inst.schedule_cost(anchor), F),
                       coverage_full_opt=cov, runtime_s=r['runtime_s'], variables=r['variables'],
                       qubits={enc: n * bits_per_task(enc, k) for enc in ENCODINGS},
                       assignment=assign_json(r['assignment']))
            if gen == 'v2':
                # cross-check with the frozen two-alternative QUBO (complexity_study.models.solve_binary)
                from instances import off
                rb = off.solve_binary(inst.payload, (inst.tasks, inst.feasible, inst.costs, inst.cfg))
                row['v2_solve_binary_cost'] = rb['cost']
                assert abs(rb['cost'] - r['cost']) < 1e-6
            rec['restricted'].append(row)
            rec['metrics'].append(dict(method=f'oracle_{gen}_k{k}', **network_metrics(inst, r['assignment'])))
            if opts.get('joint_resources', True):
                bp = BlockProblem(inst, list(range(n)), cand, anchor)
                for enc in ENCODINGS:
                    st = EncodedBlock.build(bp, enc).stats()
                    rec['joint_resources'].append(dict(generator=gen, k=k, encoding=enc, **st))
    rec['runtime_s'] = time.perf_counter() - t0
    save(out_dir / f'{inst.name}.json', rec)
    return inst.name


def stage_lns_exact(n, seed, out_dir, opts):
    inst = Instance(n, seed)
    F = inst.full_optimum['cost']
    rows = []
    gens = opts.get('gens', ALL_GENS)
    for gen in gens:
        for k in opts.get('ks', KS):
            if gen == 'v2' and k != 2:
                continue
            tpbs = sorted({tpb_for(enc, k, Q) for enc in ENCODINGS for Q in opts.get('qs', QS)})
            restricted = inst.restricted_optimum(cg.static_candidates(inst, gen, k))['cost'] if gen in cg.STATIC else None
            for tpb in tpbs:
                start, fn = cand_fn_for(inst, gen, k)
                t0 = time.perf_counter()
                final, hist, tot = run_lns(inst, start, fn, tpb, opts.get('passes', EXACT_PASSES),
                                           SolverConfig('exact'), seed_seq(inst, gen, k, tpb))
                rows.append(dict(instance=inst.name, n=n, seed=seed, generator=gen, k=k, tpb=tpb,
                                 full_cost=F, restricted_cost=restricted, history=hist,
                                 gap_history_pct=[gap_pct(h, F) for h in hist], final_cost=hist[-1],
                                 blocks=tot['blocks'], accepted=tot['accepted'], runtime_s=time.perf_counter() - t0,
                                 metrics=network_metrics(inst, final)))
    save(out_dir / f'{inst.name}.json', dict(instance=inst.name, rows=rows))
    return inst.name


def solver_list(Q, opts):
    out = []
    for m in opts.get('solvers', SOLVERS_Q):
        out += [(m, False), (m, True)]
    if Q <= opts.get('train_max_q', TRAIN_MAX_Q) and opts.get('trained', True):
        out += [('trained', False), ('trained', True)]
    return out


def qaoa_configs(opts):
    cfgs = []
    for gen, ks in opts['qaoa_gens']:
        for k in ks:
            for enc in ENCODINGS:
                if k == 2 and enc == 'domainwall':
                    continue  # identical PUBO to binary at k = 2 (both 1 qubit per task)
                for Q in opts.get('qs', QS):
                    cfgs.append((gen, k, enc, Q))
    return cfgs


def stage_qaoa(n, seed, out_dir, opts):
    inst = Instance(n, seed)
    F = inst.full_optimum['cost']
    path = out_dir / f'{inst.name}.json'
    done = load(path) if path.exists() else dict(instance=inst.name, rows=[], blocks=[])
    have = {(r['generator'], r['k'], r['encoding'], r['Q'], r['solver']) for r in done['rows']}
    deltas = opts['deltas']
    for gen, k, enc, Q in qaoa_configs(opts):
        tpb = tpb_for(enc, k, Q)
        for method, refine in solver_list(Q, opts):
            label = method + ('+ref' if refine else '')
            if (gen, k, enc, Q, label) in have:
                continue
            cfg = SolverConfig(method, enc, refine, shots=SHOTS, p=LR_P, delta=deltas[enc], **TRAIN)
            start, fn = cand_fn_for(inst, gen, k)
            blocks = []

            def hook(p, bi, block, cand, info, blocks=blocks):
                keep = {k_: v for k_, v in info.items() if k_ not in ('gammas', 'betas', 'physical_qubits')}
                blocks.append(dict(pass_=p, block=bi, **keep))
            t0 = time.perf_counter()
            final, hist, tot = run_lns(inst, start, fn, tpb, opts.get('qaoa_passes', QAOA_PASSES), cfg,
                                       seed_seq(inst, gen, k, tpb), block_hook=hook)
            row = dict(instance=inst.name, n=n, seed=seed, generator=gen, k=k, encoding=enc, Q=Q, tpb=tpb,
                       solver=label, method=method, refine=refine, full_cost=F, history=hist,
                       gap_history_pct=[gap_pct(h, F) for h in hist], final_cost=hist[-1],
                       wall_s=time.perf_counter() - t0, metrics=network_metrics(inst, final),
                       lr_p=LR_P if method in ('lr', 'lr_noisy') else None,
                       delta=deltas[enc] if method in ('lr', 'trained', 'lr_noisy') else None, **tot)
            done['rows'].append(row)
            for b in blocks:
                b.update(generator=gen, k=k, encoding=enc, Q=Q, solver=label)
            done['blocks'] += blocks
            save(path, done)
    return inst.name


def stage_noise(n, seed, out_dir, opts):
    o = dict(opts)
    o['solvers'] = ('lr_noisy', 'lr')
    o['trained'] = False
    o['qs'] = (8,)
    return stage_qaoa(n, seed, out_dir, o)


def stage_compile(n, seed, out_dir, opts):
    """Compiled 2q counts of p = 1 LR circuits for the first two full-size blocks of pass 0."""
    import circuits as qc_mod
    inst = Instance(n, seed)
    rows = []
    for gen, ks in opts['compile_gens']:
        for k in ks:
            for enc in ENCODINGS:
                for Q in opts.get('qs', QS):
                    tpb = tpb_for(enc, k, Q)
                    start, fn = cand_fn_for(inst, gen, k)
                    cand = fn(start, 0)
                    ss = seed_seq(inst, gen, k, tpb).spawn(2)[0].spawn(1)[0]
                    blocks = partition(inst, cand, tpb, np.random.default_rng(ss))
                    full_size = [b for b in blocks if len(b) == min(tpb, n)][:2]
                    for bi, block in enumerate(full_size):
                        bp = BlockProblem(inst, block, cand, start)
                        eb = EncodedBlock.build(bp, enc)
                        g, b = qs.lr_angles(1, opts['deltas'][enc])
                        circ = qc_mod.qaoa_circuit(eb, g, b, eb.scale(), measure=True)
                        t0 = time.perf_counter()
                        isa = qc_mod.compile_isa(circ)
                        st = qc_mod.two_qubit_stats(isa)
                        tv = None
                        if eb.nq <= 12:
                            phys = qc_mod.measured_physical(isa)
                            p_isa = qc_mod.ideal_probs_isa(isa, phys)
                            E = eb.energy_table()
                            p_np = qs.probabilities((E - bp.C_inc) / eb.scale(), eb.nq, g, b)
                            tv = float(0.5 * np.abs(p_isa - p_np).sum())
                        # eb.stats() also carries 'qubits'/'tasks'; the explicit values below take precedence
                        # (bug fix 2026-12-14: passing both as keywords raised TypeError on the first full run).
                        rows.append({**eb.stats(), **dict(instance=inst.name, n=n, generator=gen, k=k, encoding=enc, Q=Q,
                                         block=bi, qubits=eb.nq, tasks=len(block), compile_s=time.perf_counter() - t0,
                                         compiled_cz_p1=st['cz'], compiled_depth_p1=st['depth'],
                                         compiled_depth2q_p1=st['depth_2q'], tv_compiled_vs_numpy=tv,
                                         uses_inoperable=False)})
    save(out_dir / f'{inst.name}.json', dict(instance=inst.name, rows=rows))
    return inst.name


def calibrate(dev_cases, gen, out_path, opts):
    """Choose the LR ramp amplitude per encoding on DEV instances (shot-based CVaR_0.25)."""
    rng = np.random.default_rng(97000001)
    score = {enc: {d: [] for d in LR_GRID} for enc in ENCODINGS}
    nblocks = 0
    for n, seed in dev_cases:
        inst = Instance(n, seed)
        for k in (2, 3):
            for enc in ENCODINGS:
                for Q in (8, 12):
                    tpb = tpb_for(enc, k, Q)
                    start, fn = cand_fn_for(inst, gen, k)
                    cand = fn(start, 0)
                    blocks = partition(inst, cand, tpb, np.random.default_rng([seed, k, Q]))[:2]
                    for block in blocks:
                        bp = BlockProblem(inst, block, cand, start)
                        eb = EncodedBlock.build(bp, enc)
                        E = eb.energy_table()
                        Ehat = (E - bp.C_inc) / eb.scale()
                        nblocks += 1
                        for d in LR_GRID:
                            g, b = qs.lr_angles(LR_P, d)
                            smp = qs.sample(qs.probabilities(Ehat, eb.nq, g, b), 512, rng)
                            c = qs.cvar(eb.energy_of_indices(smp), 0.25)
                            score[enc][d].append((c - bp.C_inc) / bp.P)
    chosen = {}
    table = []
    for enc in ENCODINGS:
        means = {d: float(np.mean(v)) for d, v in score[enc].items()}
        chosen[enc] = min(means, key=lambda d: (means[d], d))
        table += [dict(encoding=enc, delta=d, mean_normalised_cvar=m) for d, m in means.items()]
    out = dict(generator=gen, lr_p=LR_P, grid=LR_GRID, chosen=chosen, blocks=nblocks, table=table,
               dev_cases=dev_cases, criterion='mean over DEV blocks of (CVaR_0.25(sampled energy) - C_inc)/P, 512 shots',
               created_utc=now())
    save(out_path, out)
    return out


def select_generator(oracle_dir):
    recs = [load(p) for p in sorted(Path(oracle_dir).glob('*.json'))]
    means = {}
    for gen in cg.HEURISTIC_STATIC:
        vals = [r_['gap_pct'] for rec in recs for r_ in rec['restricted'] if r_['generator'] == gen and r_['k'] == 3]
        means[gen] = float(np.mean(vals))
    best = min(means, key=lambda g: (means[g], g != 'lp_pa'))
    return best, means


# ============================================================================ driver
def manifest(run_dir, args, extra=None):
    import importlib.metadata as md
    pk = {}
    for name in ('numpy', 'scipy', 'qiskit', 'qiskit-aer', 'qiskit-ibm-runtime', 'highspy', 'pandas', 'matplotlib'):
        try:
            pk[name] = md.version(name)
        except Exception:  # noqa: BLE001
            pk[name] = None
    files = sorted(HERE.glob('*.py'))
    return dict(created_utc=now(), args=vars(args), python=sys.version, platform=platform.platform(),
                cpu_count=os.cpu_count(), packages=pk,
                script_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                eval_cases=EVAL_CASES, dev_cases=DEV_CASES, **(extra or {}))


def run_stage(fn, cases, out_dir, opts, workers):
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(n, s) for n, s in cases if fn is stage_qaoa or fn is stage_noise
            or not (out_dir / f'off_{n}_{s}.json').exists()]
    if not todo:
        return
    t0 = time.perf_counter()
    if workers <= 1:
        for n, s in todo:
            print(fn.__name__, fn(n, s, out_dir, opts), f'{time.perf_counter() - t0:.1f}s', flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, n, s, out_dir, opts): (n, s) for n, s in todo}
        for f in as_completed(futs):
            try:
                print(fn.__name__, f.result(), f'{time.perf_counter() - t0:.1f}s', flush=True)
            except Exception:  # noqa: BLE001
                print('FAILED', fn.__name__, futs[f], traceback.format_exc(), flush=True)
                raise


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--full', action='store_true')
    ap.add_argument('--stages', nargs='*', default=['oracle', 'select', 'lns_exact', 'calibrate', 'qaoa', 'noise', 'compile'])
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--qaoa-qs', nargs='*', type=int, default=None)
    ap.add_argument('--noise-cases', type=int, default=None, help='limit noise stage to the first N cases of each size')
    ap.add_argument('--qaoa-cases', type=int, default=None, help='limit Q=20 QAOA to the first N cases of each size')
    args = ap.parse_args()
    run = 'smoke' if args.smoke else 'full'
    run_dir = RESULTS / run
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.full and not (HERE / 'preregistration.json').exists():
        raise SystemExit('preregistration.json must exist before the full run')
    cases = DEV_CASES[:1] + DEV_CASES[3:4] if args.smoke else EVAL_CASES
    workers = min(args.workers, 3)
    started = now()
    man_path = run_dir / f'manifest_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}.json'
    save(man_path, manifest(run_dir, args, dict(started_utc=started, run=run, cases=cases)))
    opts = dict()
    if args.smoke:
        opts.update(qs=(8, 12), passes=2, qaoa_passes=1, joint_resources=True)
    if 'oracle' in args.stages:
        run_stage(stage_oracle, cases, run_dir / 'oracle', opts, workers)
    sel_path = run_dir / 'selection.json'
    if 'select' in args.stages or not sel_path.exists():
        best, means = select_generator(run_dir / 'oracle')
        save(sel_path, dict(rule='static heuristic generator with the lowest mean joint-oracle gap at k=3 '
                                 '(classical information only; tie -> lp_pa)', selected=best,
                            mean_gap_k3_pct=means, created_utc=now()))
    gen_q = load(sel_path)['selected']
    if 'lns_exact' in args.stages:
        o = dict(opts)
        if args.smoke:
            o.update(gens=('v2', gen_q, 'expand_lp_pa'), ks=(2, 3))
        run_stage(stage_lns_exact, cases, run_dir / 'lns_exact', o, workers)
    cal_path = run_dir / 'calibration.json'
    if 'calibrate' in args.stages and not cal_path.exists():
        dev = DEV_CASES[:1] if args.smoke else DEV_CASES
        calibrate(dev, gen_q, cal_path, opts)
    deltas = load(cal_path)['chosen'] if cal_path.exists() else {e: 0.5 for e in ENCODINGS}
    qopts = dict(opts, deltas=deltas, qaoa_gens=[(gen_q, (2, 3)), ('v2', (2,))])
    if 'qaoa' in args.stages:
        qset = tuple(args.qaoa_qs) if args.qaoa_qs else opts.get('qs', QS)
        small = tuple(q for q in qset if q < 20)
        if small:
            run_stage(stage_qaoa, cases, run_dir / 'qaoa', dict(qopts, qs=small), workers)
        if 20 in qset:
            sub = cases
            if args.qaoa_cases:
                sub = [c for c in cases if c[0] == 16][:args.qaoa_cases] + [c for c in cases if c[0] == 32][:args.qaoa_cases]
            run_stage(stage_qaoa, sub, run_dir / 'qaoa', dict(qopts, qs=(20,)), workers)
    if 'noise' in args.stages:
        sub = cases
        if args.noise_cases:
            sub = [c for c in cases if c[0] == 16][:args.noise_cases] + [c for c in cases if c[0] == 32][:args.noise_cases]
        nopts = dict(qopts, qaoa_gens=[(gen_q, (2, 3))])
        run_stage(stage_noise, sub, run_dir / 'noise', nopts, workers)
    if 'compile' in args.stages:
        ccases = [cases[0], cases[-1]] if args.smoke else [EVAL_CASES[0], EVAL_CASES[10]]
        copts = dict(opts, deltas=deltas, compile_gens=[(gen_q, (2, 3, 4)), ('v2', (2,))])
        run_stage(stage_compile, ccases, run_dir / 'compile', copts, workers)
    save(man_path, dict(load(man_path), finished_utc=now(), selected_generator=gen_q, lr_deltas=deltas))
    print('done', run, flush=True)


if __name__ == '__main__':
    main()
