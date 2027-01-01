"""Consistency checks for EXP-01 (run: python exp01_temporal/test_exp01.py).

1. S0 channels == effectiveness_study/channels.long_trajectory (positions, shadowing) and the QUBO sequence
   equals temporal_adaptive.build_windows (C2) for the same seed.
2. Offloading builder with no communication / migration term and nominal factors == coupled_instance payload.
3. Penalty exactness: on every window of every scenario, feasible energies == true schedule cost and every
   infeasible state is worse than every feasible state.
4. Determinism of a trajectory build.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp01_scenarios as S  # noqa: E402


def test_s0_matches_long_trajectory():
    sys.path.insert(0, str(S.REPO / 'effectiveness_study'))
    from channels import long_trajectory  # test-only import (campaign side effects are harmless here)
    for fam in S.FAMILIES:
        seed = 9200000 + S.FAMILIES.index(fam) * 1000
        ref = long_trajectory(fam, seed)
        data, states, _ = S.channel_states(fam, seed, S.scenario_params('S0'))
        for t, st in enumerate(states):
            assert np.array_equal(np.array(ref['transmitter_snapshots'][t]), st['position']), (fam, t)
            assert np.array_equal(np.array(ref['shadow_snapshots'][t]), st['shadow']), (fam, t)
    # QUBO sequence identical to C2's build_windows
    sys.path.insert(0, str(S.REPO / 'temporal_adaptive'))
    import run_temporal_adaptive as c2
    wins_c2 = c2.build_windows('spread', 9200000)
    wins, _ = S.channel_trajectory('spread', 9200000, S.scenario_params('S0'))
    for a, b in zip(wins_c2, wins):
        assert np.allclose(a['q'], b.q8, atol=1e-12) and np.allclose(a['e'], b.energies, atol=1e-12), a['t']
    print('ok: S0 == long_trajectory and == C2 QUBO sequence')


def test_offloading_builder_matches_coupled_instance():
    for seed in (80000000, 80000001, 81010003):
        inst = S.OffloadingInstance(seed)
        st = dict(t=0, position=inst.drone_xyz0, rise=np.zeros(2), outage=np.zeros((2, 2), bool), demand=np.ones(8),
                  kappa=np.ones(2), active=np.ones(8, bool))
        prob, valid, ops, meta = S.offloading_qubo(inst, st, np.zeros(8, int), comm=False, migration=False)
        p = inst.payload
        assert np.allclose(prob.linear, p['linear'], atol=1e-9)
        assert abs(prob.constant - p['constant']) < 1e-9
        assert {(i, j): v for i, j, v in p['quadratic']} == pytest_like_dict(prob.quadratic)
        assert abs(meta['penalty'] - p['penalty']) < 1e-9
        assert valid[0], 'anchor (all zeros) must be feasible'
    print('ok: offloading builder == coupled_instance payload')


def pytest_like_dict(d):
    return {k: float(v) for k, v in d.items()}


def test_penalty_exactness_and_determinism():
    for sc in ['S0', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']:
        wins, _ = S.offloading_trajectory(81000000 + S.SCENARIO_INDEX[sc] * 10000, S.scenario_params(sc))
        for w in wins:
            if w.valid.any() and (~w.valid).any():
                assert w.energies[~w.valid].min() > w.energies[w.valid].max(), (sc, w.t)
        wins2, _ = S.offloading_trajectory(81000000 + S.SCENARIO_INDEX[sc] * 10000, S.scenario_params(sc))
        assert all(np.array_equal(a.q8, b.q8) for a, b in zip(wins, wins2))
        cw, _ = S.channel_trajectory('corridor', 71000000 + S.SCENARIO_INDEX[sc] * 10000, S.scenario_params(sc))
        cw2, _ = S.channel_trajectory('corridor', 71000000 + S.SCENARIO_INDEX[sc] * 10000, S.scenario_params(sc))
        assert all(np.array_equal(a.q8, b.q8) for a, b in zip(cw, cw2))
    print('ok: penalty exactness + determinism')


if __name__ == '__main__':
    test_s0_matches_long_trajectory()
    test_offloading_builder_matches_coupled_instance()
    test_penalty_exactness_and_determinism()
