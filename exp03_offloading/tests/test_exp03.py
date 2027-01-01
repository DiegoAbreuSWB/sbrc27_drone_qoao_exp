"""Unit tests for EXP-03 (DEV / test seeds only; no EVAL instance is generated here).

Run:  python exp03_offloading/tests/test_exp03.py     (or pytest)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
sys.path.insert(0, str(REPO))

from exp03_offloading import gen, solvers as S, blocks as B, hpc_module as H  # noqa: E402
import lns as C1L  # noqa: E402  (representation_study, path added by blocks)
import candidates as C1C  # noqa: E402

C1_DEV = (16, 9701600)


def test_c1_adapter_reproduces_c1():
    I = gen.c1_instance(*C1_DEV)
    ci = I.c1
    assert abs(S.milp(I, 30)['cost'] - ci.full_optimum['cost']) < 1e-9
    lp = S.lp_relaxation(I)
    assert abs(lp['objective'] - ci.lp_relaxation['objective']) < 1e-9
    assert max(abs(lp['mass'][k] - ci.lp_relaxation['mass'][k]) for k in lp['mass']) < 1e-9
    assert S.greedy(I, 'arrival') == ci.greedy_arrival
    assert S.greedy(I, 'priority_aware') == ci.priority_aware
    cand = B.lp_candidates(I, S.greedy(I, 'priority_aware'), lp['mass'], 3)
    assert cand == C1C.static_candidates(ci, 'lp_pa', 3)


def test_lns_reproduces_c1_smoke_history():
    p = REPO / 'representation_study' / 'results' / 'smoke' / 'lns_exact' / f'off_{C1_DEV[0]}_{C1_DEV[1]}.json'
    rec = json.loads(p.read_text(encoding='utf-8'))
    row = next(r for r in rec['rows'] if r['generator'] == 'lp_pa' and r['k'] == 3 and r['tpb'] == 4)
    I = gen.c1_instance(*C1_DEV)
    lp = S.lp_relaxation(I)
    pa = S.greedy(I, 'priority_aware')
    cand = B.lp_candidates(I, pa, lp['mass'], 3)
    import run_representation as RR
    ss = RR.seed_seq(I.c1, 'lp_pa', 3, 4)
    part_ss, _ = ss.spawn(2)
    rngs = [np.random.default_rng(s) for s in part_ss.spawn(len(row['history']) - 1)]
    cur = dict(pa)
    hist = [I.schedule_cost(cur)]
    for r in rngs:
        for blk in C1L.partition(I, cand, 4, r):
            new, _ = B.solve_block(I, blk, cand, cur, B.SolverCfg('exact'), None)
            if I.schedule_cost(new) < I.schedule_cost(cur) - 1e-9:
                cur = new
        hist.append(I.schedule_cost(cur))
    assert np.allclose(hist, row['history']), (hist, row['history'])


def _ext():
    return gen.ext_instance(16, 'full', 1.0, H.EXT_DEV_SEED(16, 9))


def test_two_local_exact_on_c1_and_consistent_on_ext():
    I = gen.c1_instance(*C1_DEV)
    lp = S.lp_relaxation(I)
    pa = S.greedy(I, 'priority_aware')
    cand = B.lp_candidates(I, pa, lp['mass'], 3)
    rng = np.random.default_rng(1)
    for blk in C1L.partition(I, cand, 8, rng):
        gb = B.GBlock(I, blk, cand, pa)
        assert int(np.argmin(gb.E2l)) == int(np.argmin(gb.Eex))     # capacity one: 2-local is exact
        assert np.all(gb.E2l[~gb.feas_tab] > gb.C_inc)
    J = _ext()
    lp = S.lp_relaxation(J)
    pa = S.greedy(J, 'priority_aware')
    cand = B.lp_candidates(J, pa, lp['mass'], 3)
    for blk in C1L.partition(J, cand, 8, np.random.default_rng(2)):
        gb = B.GBlock(J, blk, cand, pa)
        f = gb.feas_tab
        assert np.allclose(gb.E2l[f], gb.cost_tab[f]) and np.allclose(gb.Eex[f], gb.cost_tab[f])
        assert np.all(gb.Eex[~f] > gb.C_inc)                          # exact penalty is sufficient
        gb.bit_tables()                                                 # asserts PUBO == choice energy on valid codes
        # exact block oracle (table) equals the block MILP
        e = np.where(gb.feas_tab, gb.cost_tab, np.inf).min()
        opts = {i: (list(cand[i]) if i in set(blk) else [pa[i]]) for i in range(J.n)}
        assert abs(S.milp(J, 30, options=opts)['cost'] - e) < 1e-7


def test_penalised_delta_matches_recompute():
    J = _ext()
    P = S.Penalised(J)
    rng = np.random.default_rng(3)
    st = S.State(P, rng.integers(0, P.sizes))
    for _ in range(300):
        i = int(rng.integers(P.n))
        k = int(rng.integers(P.sizes[i]))
        d, do = st.delta(i, k)
        before = st.total
        st.apply(i, k, do)
        fresh = S.State(P, st.x)
        assert abs(fresh.total - st.total) < 1e-6 and abs(fresh.total - before - d) < 1e-6


def test_greedy_feasible_and_generator_deterministic():
    for lvl in ('het', 'comm', 'energy', 'full'):
        a = gen.ext_instance(32, lvl, 1.5, H.EXT_DEV_SEED(32, 9))
        b = gen.ext_instance(32, lvl, 1.5, H.EXT_DEV_SEED(32, 9))
        assert a.cost == b.cost and a.use == b.use and np.array_equal(a.cap, b.cap)
        for rule in ('arrival', 'priority_aware', 'edf', 'cost'):
            assert a.is_feasible(S.greedy(a, rule))


def test_hpc_contract_smoke_task():
    from exp03_offloading.profiles import PROFILES
    cfg = dict(PROFILES['smoke'])
    t1, t2 = H.list_tasks(cfg), H.list_tasks(cfg)
    assert t1 == t2 and len({t['task_id'] for t in t1}) == len(t1)
    assert all(all(ch.isalnum() or ch in '_-.' for ch in t['task_id']) for t in t1)
    task = next(t for t in t1 if t['instance']['n'] == 8 and t['part'] == 'pipe')
    task = json.loads(json.dumps(task))
    small = dict(task, params=dict(task['params'], qaoa_solvers=['lr', 'warm'], qaoa_solvers_base=['lr'], train_evals=8,
                                   decomps=['base', 'cd'], Q_large=0))
    r1 = H.run_task(small, cfg)
    r2 = H.run_task(small, cfg)
    json.dumps(r1)
    c1 = [(r['method'], r['cost']) for r in r1['rows']]
    c2 = [(r['method'], r['cost']) for r in r2['rows']]
    assert c1 == c2


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name, flush=True)
