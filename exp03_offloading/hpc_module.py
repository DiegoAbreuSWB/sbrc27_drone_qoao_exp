"""EXP-03 / HPC-02 contract: list_tasks, run_task, analyze.

* list_tasks(cfg) -> deterministic list of tasks; one instance yields two tasks:
    <instance>__ref   classical references: LP bound, MILP (HiGHS), CP-SAT, greedies (A0
                      incumbent = arrival greedy), SA, multistart LS, GRASP, uniform sampling;
    <instance>__pipe  TA-QAOA pipeline and its loss decomposition: restricted optima of the
                      LP-guided candidate sets, LNS with the exact block oracle under several
                      decompositions and block sizes, the ideal 2-local-QUBO optimiser
                      (representation), QAOA block solvers (LR / standard / warm / uniform,
                      raw and + classical refinement), logical resource counts.
* run_task(task, cfg) -> JSON-serialisable dict; pure computation (no file output; only paths
  relative to this file are read, for code hashes).  Deterministic given the task, apart from
  solver wall times (and MILP/CP-SAT incumbents when a time limit is hit).
* analyze(results, cfg, out_dir) -> writes tables/, statistics/, figures/ under out_dir.

Imports assume the repository root on sys.path (representation_study/ is added relative to
this file by gen.py / blocks.py because its modules use flat sibling imports).
"""
from __future__ import annotations

import hashlib
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from exp03_offloading import gen  # noqa: E402
from exp03_offloading import solvers as S  # noqa: E402
from exp03_offloading import blocks as B  # noqa: E402

EXPERIMENT_ID = 'HPC-02'
CODE_FILES = ('gen.py', 'solvers.py', 'blocks.py', 'hpc_module.py', 'analysis.py', 'profiles.py')
C1_EVAL_SEED = lambda n, o: 9100000 + 100 * n + o  # noqa: E731  (C1 / SBRC integration formula)
C1_DEV_SEED = lambda n, o: 9700000 + 100 * n + o  # noqa: E731   (C1 DEV formula)
EXT_EVAL_SEED = lambda n, o: 31000000 + 10000 * n + o  # noqa: E731
EXT_DEV_SEED = lambda n, o: 37000000 + 10000 * n + o  # noqa: E731


def code_sha256() -> dict:
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in CODE_FILES if (HERE / f).exists()}


def _now():
    return datetime.now(timezone.utc).isoformat()


# ============================================================================= task list
def instance_specs(cfg: dict) -> list:
    """Deterministic instance list.  Same seed across levels and contention levels (paired design)."""
    cohort = cfg['cohort']                      # 'eval' or 'dev'
    seeds = cfg['seed_offsets']
    specs = []
    ext_seed = EXT_EVAL_SEED if cohort == 'eval' else EXT_DEV_SEED
    c1_seed = C1_EVAL_SEED if cohort == 'eval' else C1_DEV_SEED
    for n in cfg['sizes']:
        for level in cfg['levels']:
            rhos = cfg['rhos'] if level == cfg.get('sweep_level', 'full') else (cfg['ladder_rho'],)
            for rho in rhos:
                for o in seeds:
                    s = ext_seed(n, o)
                    specs.append(dict(name=f'{level}_n{n}_r{int(round(rho * 100)):03d}_s{s}', level=level, n=n,
                                      rho=float(rho), seed=s, cohort=cohort, offset=o))
        if n in cfg['c1_sizes']:
            offs = cfg['c1_offsets'].get(str(n), cfg['c1_offsets'].get('default'))
            for o in offs:
                s = c1_seed(n, o)
                specs.append(dict(name=f'c1_n{n}_s{s}', level='c1', n=n, rho=None, seed=s, cohort=cohort, offset=o))
    names = [s['name'] for s in specs]
    assert len(names) == len(set(names))
    return specs


def list_tasks(cfg: dict) -> list:
    keys = ('k', 'Q', 'Q_small', 'Q_large', 'ks_selection', 'lr_p', 'lr_delta', 'shots', 'train_p', 'train_evals',
            'warm_eps', 'passes', 'passes_more', 'decomps', 'dstar', 'qaoa_solvers', 'qaoa_solvers_base',
            'milp_time', 'cpsat_time', 'block_milp_time', 'sa_budget_per_task', 'uniform_samples_per_task',
            'resource_blocks')
    params = {k: cfg[k] for k in keys}
    out = []
    for spec in instance_specs(cfg):
        for part in ('ref', 'pipe'):
            out.append(dict(task_id=f"{spec['name']}__{part}", experiment_id=EXPERIMENT_ID, part=part,
                            instance=dict(spec), params=dict(params)))
    return out


# ============================================================================= run_task
def _inst_summary(inst):
    m = inst.meta
    return dict(n=inst.n, level=inst.level, rho=inst.rho, seed=inst.seed, name=inst.name,
                options_per_task=inst.option_count(), cells=inst.ncells,
                realised_rho_edge=m.get('realised_rho_edge'), realised_rho_link=m.get('realised_rho_link'),
                uavs=m.get('uavs'), edges=m.get('edges'), slots=m.get('slots'),
                critical_tasks=int(sum(t['cls'] == 'critical' for t in inst.tasks)))


def _rec(inst, method, a, runtime, family, **extra):
    row = dict(method=method, family=family, runtime_s=float(runtime), feasible=a is not None and inst.is_feasible(a))
    if a is not None:
        row['cost'] = inst.schedule_cost(a)
        row['metrics'] = S.network_metrics(inst, a)
    else:
        row['cost'] = None
    row.update(extra)
    return row


def run_ref(inst, P, seed):
    rows = []
    t = time.perf_counter()
    lp = S.lp_relaxation(inst)
    rows.append(dict(method='LP relaxation', family='bound', runtime_s=lp['runtime_s'], cost=None, bound=lp['objective'],
                     lp_integral=lp['integral'], lp_fractional_tasks=lp['fractional_tasks'], feasible=None))
    m = S.milp(inst, P['milp_time'])
    rows.append(_rec(inst, 'MILP (HiGHS)', m['assignment'], m['runtime_s'], 'exact', status=m['status'],
                     optimal=m['optimal'], bound=m['bound'], mip_gap=m['gap'], nodes=m['nodes'],
                     time_limit_s=m['time_limit_s'], variables=m['variables'], rows=m['rows']))
    c = S.cpsat(inst, P['cpsat_time'], seed=seed, workers=1)
    rows.append(_rec(inst, 'CP-SAT (1 worker)', c['assignment'], c['runtime_s'], 'exact', status=c['status'],
                     optimal=c['optimal'], bound=c['bound'], time_limit_s=c['time_limit_s'],
                     exact_integer_scaling=c['exact_integer_scaling']))
    greedy = {}
    for rule in ('arrival', 'priority_aware', 'edf', 'cost'):
        t = time.perf_counter()
        a = S.greedy(inst, rule)
        greedy[rule] = a
        label = 'Incumbent A0 (arrival greedy)' if rule == 'arrival' else f'Greedy {rule}'
        rows.append(_rec(inst, label, a, time.perf_counter() - t, 'greedy'))
    budget = int(P['sa_budget_per_task'] * inst.n)
    t = time.perf_counter()
    a, ev = S.sa(inst, greedy['priority_aware'], seed + 11, budget)
    rows.append(_rec(inst, 'SA', a, time.perf_counter() - t, 'heuristic', evaluations=ev, budget=budget))
    t = time.perf_counter()
    a, used, starts = S.multistart(inst, greedy['priority_aware'], seed + 12, budget)
    rows.append(_rec(inst, 'Multistart LS', a, time.perf_counter() - t, 'heuristic', evaluations=used, starts=starts))
    t = time.perf_counter()
    a, used, starts = S.grasp(inst, seed + 13, budget)
    rows.append(_rec(inst, 'GRASP', a, time.perf_counter() - t, 'heuristic', evaluations=used, starts=starts))
    ns = int(P['uniform_samples_per_task'] * inst.n)
    t = time.perf_counter()
    a, nfeas = S.uniform_global(inst, seed + 14, ns)
    rows.append(_rec(inst, 'Uniform sampling (global)', a, time.perf_counter() - t, 'control', samples=ns,
                     feasible_samples=nfeas))
    return rows


def run_pipe(inst, P, seed):
    rows = []
    blocks_res = []
    t0 = time.perf_counter()
    lp = S.lp_relaxation(inst)
    pa = S.greedy(inst, 'priority_aware')
    lp_s = time.perf_counter() - t0
    k = P['k']
    # ---------------- alternative selection: joint restricted optima (exact MILP)
    sel = []
    for kk in P['ks_selection']:
        for gen_name in ('lp_pa', 'cost_pa'):
            if gen_name == 'cost_pa' and kk != k:
                continue
            cand = B.lp_candidates(inst, pa, lp['mass'], kk) if gen_name == 'lp_pa' else B.cost_candidates(inst, pa, kk)
            r = S.milp(inst, P['milp_time'], options=cand)
            sel.append(dict(generator=gen_name, k=kk, cost=r['cost'], status=r['status'], optimal=r['optimal'],
                            bound=r['bound'], runtime_s=r['runtime_s'], variables=r['variables'],
                            joint_qubits_domainwall=inst.n * (kk - 1)))
    cand = B.lp_candidates(inst, pa, lp['mass'], k)
    import lns as C1L  # representation_study/lns.py (path added by blocks)
    ctx = dict(mass=lp['mass'], duals=lp['duals'], Wc1=C1L.interaction_weights(inst, cand),
               Wdual=B.dual_weights(inst, cand, lp['duals']))
    start_cost = inst.schedule_cost(pa)

    def lns(label, method, Q, decomp, passes, refine=False, rep='2l', hook=None):
        cfg = B.SolverCfg(method, rep=rep, refine=refine, shots=P['shots'], p=P['lr_p'], delta=P['lr_delta'],
                          train_p=P['train_p'], train_evals=P['train_evals'], epsilon=P['warm_eps'],
                          block_milp_time=P['block_milp_time'])
        tpb = B.tpb_for(Q, k)
        t = time.perf_counter()
        fin, hist, tot = B.run_lns(inst, pa, cand, tpb, passes, decomp, cfg, label, ctx, block_hook=hook)
        rows.append(dict(method=label, family='lns', solver=method, refine=refine, rep=rep, Q=Q, tpb=tpb,
                         decomp=decomp, passes=passes, cost=hist[-1], history=hist, runtime_s=time.perf_counter() - t,
                         feasible=True, metrics=S.network_metrics(inst, fin), **tot))

    Q = P['Q']
    # ---------------- decomposition (exact block oracle)
    for d in P['decomps']:
        lns(f'LNS exact Q{Q} {d} x{P["passes"]}', 'exact', Q, d, P['passes'])
    for d in ('base', 'ovl', 'cd'):
        if d in P['decomps']:
            lns(f'LNS exact Q{Q} {d} x{P["passes_more"]}', 'exact', Q, d, P['passes_more'])
    dstar = P['dstar']
    for QQ in (P['Q_small'], P['Q_large']):
        if QQ:
            for d in sorted({'base', dstar}):
                lns(f'LNS exact Q{QQ} {d} x{P["passes"]}', 'exact', QQ, d, P['passes'])
    # ---------------- representation: ideal optimiser of the 2-local QUBO
    for d in sorted({'base', dstar}):
        lns(f'LNS argmin2l Q{Q} {d} x{P["passes"]}', 'argmin2l', Q, d, P['passes'])
    # ---------------- QAOA block solvers
    for d, solvers in (('base', P['qaoa_solvers_base']), (dstar, P['qaoa_solvers'])):
        for sv in solvers:
            meth, rep = (sv.split(':') + ['2l'])[:2]
            for refine in (False, True):
                label = f'LNS {meth}{"+ref" if refine else ""}{"" if rep == "2l" else "[" + rep + "]"} Q{Q} {d} x{P["passes"]}'
                lns(label, meth, Q, d, P['passes'], refine=refine, rep=rep)
    # ---------------- logical resources of representative QAOA blocks (pass 0 of D*)
    tpb = B.tpb_for(Q, k)
    rng = np.random.default_rng(np.random.SeedSequence([inst.seed % (2 ** 32), B.stable_code('resources')]))
    blocks = B.make_partition(dstar, inst, cand, tpb, rng, pa, ctx)
    full = [b for b in blocks if len(b) == min(tpb, inst.n)][:P['resource_blocks']]
    for bi, blk in enumerate(full):
        gb = B.GBlock(inst, blk, cand, pa)
        eb = gb.encoded()
        st = eb.stats()
        E2, Eex, _, _ = gb.bit_tables()
        wx = B.walsh_counts(Eex, eb.nq)
        blocks_res.append(dict(block=bi, tasks=len(blk), qubits=eb.nq, twol_2body=st['ising_2body'],
                               twol_higher=st['ising_higher'], twol_logical_cx_per_layer=st['logical_cx'],
                               twol_pubo_terms=st['pubo_terms'], penalty_P=st['penalty_P'], penalty_A=st['penalty_A'],
                               penalty_to_spread=st['penalty_to_spread'], exact_terms=wx['terms'],
                               exact_2body=wx['two_body'], exact_higher=wx['higher'], exact_max_weight=wx['max_weight'],
                               exact_logical_cx_per_layer=wx['logical_cx'],
                               higher_order_cells=int(sum(1 for (u, a, v, b) in gb.s)),
                               choice_states=gb.N, feasible_choice_fraction=float(gb.feas_tab.mean())))
    return dict(rows=rows, selection=sel, resources=blocks_res, start_cost=start_cost, lp_objective=lp['objective'],
                lp_integral=lp['integral'], lp_fractional_tasks=lp['fractional_tasks'], lp_runtime_s=lp_s,
                candidate_k=k)


def run_task(task: dict, cfg: dict) -> dict:
    t0 = time.perf_counter()
    started = _now()
    spec = task['instance']
    P = task['params']
    inst = gen.make_instance(spec)
    seed = int(spec['seed'])
    out = dict(task_id=task['task_id'], experiment_id=EXPERIMENT_ID, part=task['part'], instance=spec,
               instance_summary=_inst_summary(inst), params=P, started_utc=started)
    if task['part'] == 'ref':
        out['rows'] = run_ref(inst, P, seed)
    elif task['part'] == 'pipe':
        out.update(run_pipe(inst, P, seed))
    else:
        raise ValueError(task['part'])
    out.update(finished_utc=_now(), wall_s=time.perf_counter() - t0, status='ok', code_sha256=code_sha256(),
               python=sys.version.split()[0], platform=platform.platform())
    return _jsonable(out)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


# ============================================================================= analyze
def analyze(results: list, cfg: dict, out_dir: str) -> dict:
    from exp03_offloading import analysis
    return analysis.run(results, cfg, out_dir)
