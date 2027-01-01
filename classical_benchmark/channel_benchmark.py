"""T05/T08 channels: strong classical solvers, incremental reconfiguration, network metrics, proxy-vs-QoS.

Instance sets (SBRC generators and seeds, regenerated deterministically and checked against
the stored artefacts when present):
  static108  run_study.py campaign subset with stored scenarios: 4 geometries x n in {6,8,12} x
             seed offsets 0..2 (seed 8000000 + 100000 f + 100 n + o) x 3 snapshots; previous =
             deployed policy (alternating -> steepest descent each snapshot), as in run_study.py.
  scale84    effectiveness_study/channels.py::scale: n in {8,12,16,24,32,48,64}, 4 geometries x 3
             seeds (9300000 + 10000 f + 100 n + o), snapshot 1, previous alternating.
  temporal   effectiveness_study/channels.py::long_trajectory: 4 geometries x 5 seeds
             (9200000 + 1000 f + o), 8 links, 20 windows of 2 s. Open loop: common previous =
             deployed "previous + local" chain (as the original study). Closed loop: every policy
             deploys its own decision, which becomes the previous assignment of the next window.

Solvers: exact enumeration (n <= 16), MILP (HiGHS via algorithms.exact_milp), CP-SAT (OR-Tools,
workers recorded), SA from previous / from random (algorithms.simulated_annealing), multistart16
(algorithms.multistart_local), GRASP, sequential greedy, Goemans-Williamson SDP (cvxpy+CLARABEL,
256 seeded hyperplanes: pure rounding, rounding + previous candidate [= algorithms.sdp_rounding],
rounding + local search), incremental reconfiguration (local search from previous, switching cost
in the objective), reuse previous (A0 incumbent only).

Usage: python channel_benchmark.py --mode smoke|full [--workers 2] [--sets static108,scale84,temporal]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cb_common as C

import numpy as np

import model as ch
import algorithms as qa
import channels as echan          # effectiveness_study/channels.py (long_trajectory)
import network_metrics as NM

FAMILIES = ch.FAMILIES
TIME_LIMIT = {'smoke': 3.0, 'full': 10.0}


# ======================================================================================
# Solvers
# ======================================================================================
def cpsat_channels(m, seed, time_limit, workers=1, scale=1_000_000):
    from ortools.sat.python import cp_model
    n = m.qubits
    model = cp_model.CpModel()
    x = [model.new_bool_var(f'x{i}') for i in range(n)]
    terms = []
    error = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            w = float(m.weights[i, j])
            if w == 0:
                continue
            coef = int(round(w * scale))
            error += abs(w - coef / scale)
            same = model.new_bool_var(f's{i}_{j}')
            model.add(x[i] == x[j]).only_enforce_if(same)
            model.add(x[i] != x[j]).only_enforce_if(same.Not())
            terms.append(coef * same)
    for i in range(n):
        w = float(m.switching[i])
        coef = int(round(w * scale))
        error += abs(w - coef / scale)
        terms.append(coef * (x[i] if m.previous[i] == 0 else 1 - x[i]))
    model.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed % (2 ** 31))
    t = time.perf_counter()
    status = solver.solve(model)
    el = time.perf_counter() - t
    bits = np.array([solver.value(v) for v in x]) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    bound = float(m.noise_constant + solver.best_objective_bound / scale - error)
    return bits, dict(status=solver.status_name(status), certified_lower_bound=bound, rounding_error=error,
                      runtime_s=el, workers=int(workers), time_limit_s=float(time_limit))


def sdp_vectors(m):
    """Same relaxation as algorithms.sdp_rounding (one anchor, CLARABEL)."""
    import cvxpy as cp
    n = m.qubits
    k = n + 1
    anchor0 = n
    X = cp.Variable((k, k), symmetric=True)
    objective = (.25 * cp.sum(cp.multiply(m.weights, 1 - X[:n, :n])) +
                 .5 * cp.sum(cp.multiply(m.switching, 1 + cp.multiply(1 - 2 * m.previous, X[:n, anchor0]))))
    problem = cp.Problem(cp.Maximize(objective), [X >> 0, cp.diag(X) == 1])
    problem.solve(solver='CLARABEL', verbose=False)
    if X.value is None:
        raise RuntimeError('SDP failed: ' + str(problem.status))
    vals, vecs = np.linalg.eigh((X.value + X.value.T) / 2)
    return vecs @ np.diag(np.sqrt(np.maximum(vals, 0))), problem.status, float(problem.value)


def gw_variants(m, seed, rounds=256):
    t = time.perf_counter()
    vectors, status, value = sdp_vectors(m)
    sdp_s = time.perf_counter() - t
    n = m.qubits
    k = n + 1
    rng = np.random.default_rng(seed)
    pure, pure_v = None, np.inf
    best, best_v = m.previous.copy(), m.cost(m.previous)     # algorithms.sdp_rounding semantics
    for _ in range(rounds):
        signs = (vectors @ rng.normal(size=k)) > 0
        bits = np.logical_xor(signs[:n], signs[n]).astype(int)
        v = m.cost(bits)
        if v < pure_v:
            pure, pure_v = bits, v
        if v < best_v:
            best, best_v = bits, v
    round_s = time.perf_counter() - t - sdp_s
    t2 = time.perf_counter()
    local, ev = ch.local_search(m, pure)
    ls_s = time.perf_counter() - t2
    meta = dict(sdp_status=status, sdp_value=value, sdp_s=sdp_s, rounding_s=round_s, roundings=rounds)
    return {'GW-SDP (pure rounding)': (pure, sdp_s + round_s, rounds, meta),
            'GW-SDP (+previous candidate)': (best, sdp_s + round_s, rounds + 1, meta),
            'GW-SDP + local': (local, sdp_s + round_s + ls_s, rounds + ev, meta)}


def grasp_channels(m, seed, starts=16, alpha=0.3, local=True):
    """GRASP for weighted Max-Cut with local fields (Festa et al. style construction).

    Construction: at each step every (unassigned link, channel) pair is a candidate with greedy
    cost = interference with already-assigned co-channel links + switching field; the RCL holds
    the pairs with cost <= c_min + alpha (c_max - c_min); one is drawn uniformly. Then steepest
    1-flip descent (model.local_search). alpha = 0.3 fixed a priori. ``alpha=0, starts=1,
    local=False`` is the deterministic sequential greedy (ties -> lowest index)."""
    rng = np.random.default_rng(seed)
    n = m.qubits
    W = m.weights
    field = np.stack([m.switching * (m.previous != 0), m.switching * (m.previous != 1)], axis=1)
    best, best_v, evals = None, np.inf, 0
    for _ in range(starts):
        cost = field.copy()                      # cost[v, c]
        unassigned = np.ones(n, bool)
        x = -np.ones(n, int)
        for _step in range(n):
            cand = np.where(unassigned[:, None], cost, np.inf)
            evals += 2 * int(unassigned.sum())
            finite = cand[np.isfinite(cand)]
            lo, hi = finite.min(), finite.max()
            if alpha > 0:
                rcl = np.argwhere(cand <= lo + alpha * (hi - lo) + 1e-15)
                v, c = rcl[int(rng.integers(len(rcl)))]
            else:
                v, c = np.unravel_index(int(np.argmin(cand)), cand.shape)
            x[v] = c
            unassigned[v] = False
            cost[:, c] += W[:, v]
        if local:
            x, ev = ch.local_search(m, x)
            evals += ev
        v = m.cost(x)
        if v < best_v:
            best, best_v = np.asarray(x, int).copy(), v
    return best, evals


_WARM = {'done': False}


def warmup():
    """Pay one-off import/compilation costs of cvxpy/CLARABEL and OR-Tools outside the timed region."""
    if _WARM['done']:
        return
    data = ch.scenario('spread', 4, 1)
    m = ch.build_model(data, 0, np.arange(4) % 2)
    sdp_vectors(m)
    cpsat_channels(m, 1, 1.0)
    qa.exact_milp(m, 1.0)
    _WARM['done'] = True


def solve_methods(m, seed, n, time_limit, energies=None, replicates=3, heavy=True):
    """All channel solvers on one window model. Returns {method: (bits, runtime_s, evaluations, extra)}."""
    warmup()
    out = {}
    t = time.perf_counter()
    out['Reuse previous (A0)'] = (m.previous.copy(), time.perf_counter() - t, 1, {})
    t = time.perf_counter()
    x, ev = ch.local_search(m, m.previous)
    out['Incremental (previous + local)'] = (x, time.perf_counter() - t, ev, {})
    if n <= 16:
        t = time.perf_counter()
        e = ch.all_energies(m) if energies is None else energies
        out['Exact enumeration'] = (ch.bits_table(n)[int(np.argmin(e))].astype(int), time.perf_counter() - t, len(e), {})
    if heavy:
        r = qa.exact_milp(m, time_limit)
        out['MILP (HiGHS)'] = (r['bits'], r['runtime_s'], None, dict(status=r['status'], bound=r['bound'],
                                                                     time_limit_s=time_limit))
        bits, meta = cpsat_channels(m, seed, time_limit, workers=1)
        out['CP-SAT (1 worker)'] = (bits, meta['runtime_s'], None, meta)
        for name, val in gw_variants(m, seed).items():
            out[name] = val
    for k in range(replicates):
        s = int(seed + 1000 * k)
        t = time.perf_counter()
        x, ev = qa.simulated_annealing(m, m.previous, s)
        out[f'SA from previous#{k}'] = (x, time.perf_counter() - t, ev, dict(sa_seed=s))
        t = time.perf_counter()
        start = np.random.default_rng(s + 5).integers(0, 2, n)
        x, ev = qa.simulated_annealing(m, start, s)
        out[f'SA from random#{k}'] = (x, time.perf_counter() - t, ev, dict(sa_seed=s))
        t = time.perf_counter()
        x, ev = qa.multistart_local(m, s)
        out[f'Multistart16#{k}'] = (x, time.perf_counter() - t, ev, dict(rng_seed=s))
        t = time.perf_counter()
        x, ev = grasp_channels(m, s + 1)
        out[f'GRASP#{k}'] = (x, time.perf_counter() - t, ev, dict(rng_seed=s + 1))
    t = time.perf_counter()
    x, ev = grasp_channels(m, seed, starts=1, alpha=0.0, local=False)
    out['Greedy (sequential)'] = (x, time.perf_counter() - t, ev, {})
    return out


def method_rows(identity, m, data, snapshot, solved, reference, reference_kind, best_known=None):
    rows = []
    for name, (bits, runtime, evals, extra) in solved.items():
        base_name, _, rep = name.partition('#')
        row = dict(identity, method=base_name, replicate=int(rep) if rep else 0, runtime_s=runtime,
                   evaluations=evals, reference_cost=reference, reference_kind=reference_kind)
        row.update({(k if k not in row else f'solver_{k}'): v for k, v in extra.items()
                    if not isinstance(v, (list, np.ndarray))})
        if bits is None:
            row.update(solved=False)
            rows.append(row)
            continue
        bits = np.asarray(bits, int)
        cost = m.cost(bits)
        row.update(solved=True, cost=cost, bits=bits.tolist(),
                   gap_pct=100 * (cost - reference) / abs(reference) if reference is not None else None,
                   gap_best_known_pct=100 * (cost - best_known) / abs(best_known) if best_known is not None else None,
                   is_optimal=bool(reference is not None and reference_kind == 'exact' and cost <= reference + 1e-9 * max(1, abs(reference))),
                   **NM.channel_metrics(data, snapshot, m, bits))
        rows.append(row)
    return rows


# ======================================================================================
# Instance sets
# ======================================================================================
def static_job(args):
    family, n, offset, mode = args
    fi = FAMILIES.index(family)
    seed = 8000000 + fi * 100000 + n * 100 + offset
    data = ch.scenario(family, n, seed)
    stored_path = C.REPO / 'uav_channel_reconfiguration/results/main/scenarios' / f'{family}_{n}_{seed}.json'
    stored = C.load_json(stored_path) if stored_path.exists() else None
    previous = np.arange(n) % 2
    rows, align = [], []
    for snapshot in range(3):
        t = time.perf_counter()
        m = ch.build_model(data, snapshot, previous)
        build_s = time.perf_counter() - t
        if stored is not None:
            sm = ch.ChannelModel.deserialize(stored['models'][snapshot])
            assert np.allclose(sm.weights, m.weights) and np.array_equal(sm.previous, m.previous), 'static regeneration mismatch'
        e = ch.all_energies(m)
        opt = float(e.min())
        ident = dict(set='static108', family=family, links=n, seed=seed, seed_offset=offset, snapshot=snapshot,
                     scenario=f'{family}_{n}_{offset}', build_s=build_s, matches_stored=stored is not None)
        solved = solve_methods(m, seed + snapshot, n, TIME_LIMIT[mode], energies=e, replicates=3 if mode == 'full' else 1)
        rows += method_rows(ident, m, data, snapshot, solved, opt, 'exact')
        al = NM.service_alignment(data, snapshot, m, energies=e)
        align.append(dict(ident, **al))
        previous = ch.local_search(m, previous)[0]
    return dict(key=f'{family}_{n}_{offset}', rows=rows, align=align)


def scale_job(args):
    family, n, offset, mode = args
    fi = FAMILIES.index(family)
    seed = 9300000 + fi * 10000 + n * 100 + offset
    data = ch.scenario(family, n, seed)
    previous = np.arange(n) % 2
    t = time.perf_counter()
    m = ch.build_model(data, 1, previous)
    build_s = time.perf_counter() - t
    stored_path = C.REPO / 'effectiveness_study/results/channel_scale/models' / f'{family}_{n}_{seed}.json'
    matches = None
    if stored_path.exists():
        sm = ch.ChannelModel.deserialize(C.load_json(stored_path)['model'])
        matches = bool(np.allclose(sm.weights, m.weights))
        assert matches, 'scale regeneration mismatch'
    e = ch.all_energies(m) if n <= 16 else None
    ident = dict(set='scale84', family=family, links=n, seed=seed, seed_offset=offset, snapshot=1,
                 build_s=build_s, matches_stored=matches)
    solved = solve_methods(m, seed, n, TIME_LIMIT[mode], energies=e, replicates=3 if mode == 'full' else 1)
    costs = [m.cost(v[0]) for v in solved.values() if v[0] is not None]
    best_known = float(min(costs))
    if e is not None:
        reference, kind = float(e.min()), 'exact'
    else:
        milp = solved.get('MILP (HiGHS)')
        if milp and milp[3].get('status') == 'OPTIMAL':
            reference, kind = m.cost(milp[0]), 'milp_certified'
        else:
            reference, kind = best_known, 'best_known'
    rows = method_rows(ident, m, data, 1, solved, reference, kind, best_known)
    align = []
    if n <= 12:
        align.append(dict(ident, **NM.service_alignment(data, 1, m, energies=e)))
    return dict(key=f'{family}_{n}_{offset}', rows=rows, align=align)


CLOSED_LOOP = ['Exact (myopic re-solve)', 'Incremental (previous + local)', 'Reuse previous (A0)', 'Multistart16',
               'SA from previous', 'GW-SDP (+previous candidate)', 'GRASP', 'Greedy (sequential)',
               'Threshold-weighted QUBO (exact)', 'Service-lex (non-QUBO, exact)',
               'Exact (myopic re-solve) rho x10', 'Incremental (previous + local) rho x10']


def closed_loop_step(policy, data, t, previous, seed):
    rho10 = policy.endswith('rho x10')
    d = dict(data, switching_coefficient=data['switching_coefficient'] * 10) if rho10 else data
    m = ch.build_model(d, t, previous)
    tt = time.perf_counter()
    name = policy.replace(' rho x10', '')
    if name == 'Exact (myopic re-solve)':
        x = ch.bits_table(8)[int(np.argmin(ch.all_energies(m)))].astype(int)
    elif name == 'Incremental (previous + local)':
        x = ch.local_search(m, previous)[0]
    elif name == 'Reuse previous (A0)':
        x = np.asarray(previous, int).copy()
    elif name == 'Multistart16':
        x = qa.multistart_local(m, seed)[0]
    elif name == 'SA from previous':
        x = qa.simulated_annealing(m, previous, seed)[0]
    elif name == 'GW-SDP (+previous candidate)':
        x = qa.sdp_rounding(m, seed)[0]
    elif name == 'GRASP':
        x = grasp_channels(m, seed)[0]
    elif name == 'Greedy (sequential)':
        x = grasp_channels(m, seed, starts=1, alpha=0.0, local=False)[0]
    elif name == 'Threshold-weighted QUBO (exact)':
        tw, _, _ = NM.threshold_weighted_model(data, t, previous)
        x = ch.bits_table(8)[int(np.argmin(ch.all_energies(tw)))].astype(int)
    elif name == 'Service-lex (non-QUBO, exact)':
        arr = NM.state_arrays(data, t, m)
        e = ch.all_energies(m)
        x = ch.bits_table(8)[NM._lexi_index([arr['critical_links_on_time'], arr['links_on_time']], e)].astype(int)
    else:
        raise ValueError(policy)
    runtime = time.perf_counter() - tt
    # evaluate in the ORIGINAL proxy (rho x1) with this policy's own previous assignment
    m_eval = ch.build_model(data, t, previous)
    e = ch.all_energies(m_eval)
    return np.asarray(x, int), m_eval, float(e.min()), runtime


def temporal_job(args):
    family, offset, mode = args
    fi = FAMILIES.index(family)
    seed = 9200000 + fi * 1000 + offset
    data = echan.long_trajectory(family, seed)
    stored_path = C.REPO / 'effectiveness_study/results/channel_temporal/trajectories' / f'{family}_{seed}.json'
    matches = None
    if stored_path.exists():
        st = C.load_json(stored_path)
        matches = bool(np.allclose(np.array(st['transmitter_snapshots']), np.array(data['transmitter_snapshots'])) and
                       np.allclose(np.array(st['shadow_snapshots']), np.array(data['shadow_snapshots'])))
        assert matches, 'trajectory regeneration mismatch'
    windows = 20 if mode == 'full' else 4
    rows, align, closed = [], [], []
    previous = np.arange(8) % 2
    for t in range(windows):
        cur = dict(data, shadow_db=data['shadow_snapshots'][t])
        tb = time.perf_counter()
        m = ch.build_model(cur, t, previous)
        build_s = time.perf_counter() - tb
        e = ch.all_energies(m)
        ident = dict(set='temporal', family=family, links=8, seed=seed, seed_offset=offset, snapshot=t,
                     trajectory=f'{family}_{seed}', build_s=build_s, matches_stored=matches, window_s=2.0)
        solved = solve_methods(m, seed + t, 8, TIME_LIMIT[mode], energies=e, replicates=1)
        rows += method_rows(ident, m, cur, t, solved, float(e.min()), 'exact')
        align.append(dict(ident, **NM.service_alignment(cur, t, m, energies=e)))
        previous = ch.local_search(m, previous)[0]          # deployed chain (original study)
    # closed loop: each policy deploys its own decision
    for policy in CLOSED_LOOP:
        prev = np.arange(8) % 2
        for t in range(windows):
            cur = dict(data, shadow_db=data['shadow_snapshots'][t])
            x, m_eval, opt, runtime = closed_loop_step(policy, cur, t, prev, seed + t)
            cost = m_eval.cost(x)
            closed.append(dict(set='temporal_closed_loop', family=family, seed=seed, trajectory=f'{family}_{seed}',
                               snapshot=t, policy=policy, runtime_s=runtime, window_s=2.0, cost=cost,
                               gap_pct=100 * (cost - opt) / abs(opt), bits=x.tolist(),
                               **NM.channel_metrics(cur, t, m_eval, x)))
            prev = x
    return dict(key=f'{family}_{seed}', rows=rows, align=align, closed=closed)


# ======================================================================================
def run_set(name, job, units, out, workers):
    ckpt = out / f'checkpoint_{name}.jsonl'
    done = {r['key'] for r in C.read_jsonl(ckpt)}
    todo = [u for u in units if _key(name, u) not in done]
    print(f'{name}: {len(done)} done, {len(todo)} to run', flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(2, workers))) as ex:
            for res in ex.map(job, todo):
                C.append_jsonl(ckpt, res)
                print('  done', name, res['key'], flush=True)
    keys = {_key(name, u) for u in units}
    return [r for r in C.read_jsonl(ckpt) if r['key'] in keys]


def _key(name, u):
    if name == 'temporal':
        family, offset, _ = u
        return f'{family}_{9200000 + FAMILIES.index(family) * 1000 + offset}'
    family, n, offset, _ = u
    return f'{family}_{n}_{offset}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--sets', default='static108,scale84,temporal')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (C.RESULTS / args.mode / 'channels')
    out.mkdir(parents=True, exist_ok=True)
    started = C.now()
    sets = args.sets.split(',')
    if args.mode == 'full':
        static_units = [(f, n, o, 'full') for f in FAMILIES for n in (6, 8, 12) for o in range(3)]
        scale_units = [(f, n, o, 'full') for n in (64, 48, 32, 24, 16, 12, 8) for f in FAMILIES for o in range(3)]
        temporal_units = [(f, o, 'full') for f in FAMILIES for o in range(5)]
    else:
        static_units = [('spread', 6, 0, 'smoke'), ('clustered', 8, 0, 'smoke')]
        scale_units = [('spread', 8, 0, 'smoke'), ('corridor', 24, 0, 'smoke')]
        temporal_units = [('crossing', 0, 'smoke')]
    seeds = dict(static='8000000+100000*f+100*n+o (o=0..2), method seed = seed+snapshot, replicate k: +1000k',
                 scale='9300000+10000*f+100*n+o (o=0..2), replicate k: +1000k',
                 temporal='9200000+1000*f+o (o=0..4), window seed = seed+t',
                 grasp='replicate seed + 1', sa_random_start='np.random.default_rng(s+5)')
    C.write_manifest(out, script='classical_benchmark/channel_benchmark.py', args=vars(args) | {'out': str(out)},
                     seeds=seeds, started_utc=started, extra={'status': 'running', 'time_limit_s': TIME_LIMIT[args.mode]})
    summary = {}
    if 'static108' in sets:
        res = run_set('static108', static_job, static_units, out, args.workers)
        C.write_csv(out / 'static108_methods.csv', [x for r in res for x in r['rows']])
        C.write_csv(out / 'static108_service_alignment.csv', [x for r in res for x in r['align']])
        summary['static108_units'] = len(res)
    if 'scale84' in sets:
        res = run_set('scale84', scale_job, scale_units, out, args.workers)
        C.write_csv(out / 'scale84_methods.csv', [x for r in res for x in r['rows']])
        C.write_csv(out / 'scale84_service_alignment.csv', [x for r in res for x in r['align']])
        summary['scale84_units'] = len(res)
    if 'temporal' in sets:
        res = run_set('temporal', temporal_job, temporal_units, out, args.workers)
        C.write_csv(out / 'temporal_methods.csv', [x for r in res for x in r['rows']])
        C.write_csv(out / 'temporal_service_alignment.csv', [x for r in res for x in r['align']])
        C.write_csv(out / 'temporal_closed_loop.csv', [x for r in res for x in r['closed']])
        summary['temporal_units'] = len(res)
    C.write_manifest(out, script='classical_benchmark/channel_benchmark.py', args=vars(args) | {'out': str(out)},
                     seeds=seeds, started_utc=started, ended_utc=C.now(),
                     extra={'status': 'complete', 'time_limit_s': TIME_LIMIT[args.mode], **summary,
                            'cpsat_workers': 1, 'sdp_solver': 'CLARABEL', 'sdp_roundings': 256})
    print('channels complete', flush=True)


if __name__ == '__main__':
    sys.exit(main())
