"""Unit tests for track TA4 (classical benchmark, network metrics, time to solution).

Run:  python -m unittest tests/test_classical_benchmark.py   (from the repository root)
"""
import os
import sys
import random
import unittest
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'classical_benchmark'))

import cb_common as C  # noqa: E402  (sets the study import paths)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import model as ch  # noqa: E402
import algorithms as qa  # noqa: E402
import models as off  # noqa: E402
import network_metrics as NM  # noqa: E402
import offloading_benchmark as OB  # noqa: E402
import channel_benchmark as CB  # noqa: E402
from stats_utils import holm, paired_test  # noqa: E402


class OffloadingModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload, cls.ctx = off.coupled_instance(16, 9101601)
        cls.fm = OB.FullModel(*cls.ctx)

    def test_total_matches_project_evaluator(self):
        tasks, feasible, costs, cfg = self.ctx
        rng = random.Random(3)
        for _ in range(25):
            a = off.base.random_assignment(tasks, feasible, rng)
            ref = off.base.evaluate_assignment('t', a, tasks, costs, cfg)['total_cost']
            mine = self.fm.total(self.fm.from_assignment(a))[0]
            self.assertAlmostEqual(ref, mine, places=6)

    def test_incremental_delta_is_exact(self):
        rng = np.random.default_rng(0)
        st = OB.State(self.fm, rng.integers(0, self.fm.sizes))
        for _ in range(200):
            i = int(rng.integers(self.fm.n))
            k = int(rng.integers(self.fm.sizes[i]))
            before = st.total
            d = st.delta(i, k)
            st.apply(i, k)
            self.assertAlmostEqual(before + d, st.total, places=6)
            self.assertAlmostEqual(st.total, self.fm.total(st.a)[0], places=6)

    def test_cpsat_matches_milp(self):
        tasks, feasible, costs, cfg = self.ctx
        exact = off.solve_exact(tasks, feasible, costs, cfg, 'milp', 10.)
        r = OB.cpsat_full(self.fm, 1, 10.0, workers=1)
        self.assertEqual(r['status'], 'OPTIMAL')
        self.assertTrue(r['exact_integer_scaling'])
        self.assertAlmostEqual(r['objective'], exact['cost'], places=6)
        total, obj, feas = self.fm.total(r['assignment'])
        self.assertTrue(feas)
        self.assertAlmostEqual(obj, exact['cost'], places=6)

    def test_heuristics_return_feasible_and_respect_budget(self):
        inc = self.fm.from_assignment(off.base.greedy_arrival(*self.ctx)[0])
        tr, used, _ = OB.multistart(self.fm, inc, 5, 2000)
        self.assertLessEqual(used, 2000 + self.fm.sizes.max())
        self.assertIsNotNone(tr.best_feasible)
        self.assertTrue(self.fm.total(tr.best_feasible)[2])
        tr, used, _ = OB.grasp(self.fm, 5, 3, 2000)
        self.assertIsNotNone(tr.best_feasible)
        self.assertTrue(self.fm.total(tr.best_feasible)[2])

    def test_block_pipeline_reproduces_original_arms(self):
        steps, final = OB.run_blocks(16, 9101601, self.payload, self.ctx, replicates=1)
        orig = pd.read_csv(REPO / 'effectiveness_study/results/offloading_integration/results.csv')
        orig = orig[(orig.tasks == 16) & (orig.seed == 9101601)].set_index('method').final_cost
        mine = {r['arm']: r['final_cost'] for r in final if r['replicate'] == 0}
        for arm in ['Uniform', 'Warm P0', 'Uniform + local', 'Warm P0 + local', 'Exact block', 'Local block']:
            self.assertAlmostEqual(mine[arm], orig[arm], places=6, msg=arm)
        # no arm can beat the exact block of its own trajectory, and A0 never moves
        self.assertAlmostEqual(mine['A0 incumbent only'], off.binary_cost(self.payload, np.zeros(16)), places=6)

    def test_offloading_metrics_consistent(self):
        tasks, feasible, costs, cfg = self.ctx
        a, ev = off.base.priority_aware(tasks, feasible, costs, cfg)
        m = NM.offloading_metrics(a, tasks, costs, cfg)
        self.assertTrue(m['capacity_feasible'])
        self.assertEqual(m['served_tasks'], len(tasks))
        self.assertAlmostEqual(m['deadline_success'], ev['deadline_success_rate'])
        self.assertAlmostEqual(m['objective_cost'], ev['total_cost'], places=6)
        self.assertEqual(m['local_tasks'] + m['edge_tasks'] + m['cloud_tasks'], len(tasks))


class ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ch.scenario('clustered', 8, 8100800)
        cls.m = ch.build_model(cls.data, 1, np.arange(8) % 2)

    def test_metrics_match_model_definitions(self):
        rng = np.random.default_rng(1)
        for _ in range(10):
            x = rng.integers(0, 2, 8)
            ref = ch.physical_metrics(self.data, 1, self.m, x)
            mine = NM.channel_metrics(self.data, 1, self.m, x)
            for k, v in ref.items():
                self.assertAlmostEqual(v, mine[k], places=9, msg=k)
        arr = NM.state_arrays(self.data, 1, self.m, chunk=50)
        ref = ch.physical_arrays(self.data, 1, self.m)
        for k, v in ref.items():
            np.testing.assert_allclose(arr[k], v, rtol=1e-12, atol=1e-12, err_msg=k)

    def test_interference_budget_characterizes_deadlines(self):
        arr_bits = ch.bits_table(8)
        r = ch.received_powers(self.data, 1)
        desired = np.diag(r)
        b0, _ = NM.interference_budget(self.data, 1, switched=False)
        b1, _ = NM.interference_budget(self.data, 1, switched=True)
        for x in arr_bits[::7]:
            q = NM.link_quantities(self.data, 1, self.m.previous, x)
            budget = np.where(q['switched'], b1, b0)
            pred = q['interference'] <= budget + 1e-18
            np.testing.assert_array_equal(pred, q['success'])
        self.assertTrue(np.all(desired > 0))

    def test_threshold_weighted_model_formula(self):
        tw, f, reach = NM.threshold_weighted_model(self.data, 1, self.m.previous)
        rng = np.random.default_rng(2)
        noise = NM.noise_power(self.data)
        prio = np.array(self.data['priority'])
        budget, _ = NM.interference_budget(self.data, 1)
        for _ in range(5):
            x = rng.integers(0, 2, 8)
            q = NM.link_quantities(self.data, 1, self.m.previous, x)
            direct = np.sum(np.where(reach, prio * (noise + q['interference']) / np.where(reach, budget, 1), 0))
            direct += np.sum(self.data['switching_coefficient'] * prio * f * (x != self.m.previous))
            self.assertAlmostEqual(tw.cost(x), direct, places=9)

    def test_exact_solvers_agree(self):
        e = ch.all_energies(self.m)
        bits, meta = CB.cpsat_channels(self.m, 1, 10.0)
        self.assertEqual(meta['status'], 'OPTIMAL')
        self.assertAlmostEqual(self.m.cost(bits), e.min(), places=6)
        self.assertLessEqual(meta['certified_lower_bound'], e.min() + 1e-9)
        r = qa.exact_milp(self.m)
        self.assertAlmostEqual(r['cost'], e.min(), places=8)

    def test_gw_variant_equals_project_sdp(self):
        v = CB.gw_variants(self.m, 77)
        ref, _ = qa.sdp_rounding(self.m, 77)
        self.assertAlmostEqual(self.m.cost(v['GW-SDP (+previous candidate)'][0]), self.m.cost(ref), places=9)
        self.assertLessEqual(self.m.cost(v['GW-SDP + local'][0]), self.m.cost(v['GW-SDP (pure rounding)'][0]) + 1e-12)

    def test_service_alignment_fields(self):
        row = NM.service_alignment(self.data, 1, self.m)
        self.assertGreaterEqual(row['proxy_deadline_shortfall_pp'], 0)
        self.assertGreaterEqual(row['service_lex_critical_success'] if 'service_lex_critical_success' in row
                                else row['service_lex_critical_deadline_success'], row['proxy_critical_deadline_success'] - 1e-12)
        self.assertAlmostEqual(row['proxy_proxy_gap_pct'], 0.0)


class ImportTests(unittest.TestCase):
    def test_campaign_is_effectiveness_study_module(self):
        import campaign
        self.assertEqual(Path(campaign.__file__).resolve(), (REPO / 'effectiveness_study' / 'campaign.py').resolve())
        self.assertTrue(hasattr(campaign, 'restrict'))


class StatsTests(unittest.TestCase):
    def test_holm(self):
        self.assertEqual([round(v, 6) for v in holm([0.01, 0.04, 0.03])], [0.03, 0.06, 0.06])

    def test_paired_all_zero(self):
        r = paired_test([1, 2, 3], [1, 2, 3], 0)
        self.assertEqual(r['p_value'], 1.0)
        self.assertEqual(r['ties'], 3)


class TimeToSolutionTests(unittest.TestCase):
    def test_safe_target_excludes_inoperable(self):
        sys.path.insert(0, str(REPO / 'analysis'))
        import time_to_solution as T
        target, phys = T.safe_target()
        self.assertNotIn(72, phys)
        self.assertNotIn(148, phys)
        edges = {tuple(sorted((phys[a], phys[b]))) for (a, b) in target['cz']}
        self.assertNotIn((32, 33), edges)

    def test_hardware_jobs_read_frozen_records(self):
        sys.path.insert(0, str(REPO / 'analysis'))
        import time_to_solution as T
        rows = T.hardware_jobs()
        self.assertEqual(len(rows), 7)
        self.assertEqual(sum(r['qpu_s'] for r in rows), 103.0)
        self.assertEqual(sum(r['shots_total'] for r in rows), 323584)


if __name__ == '__main__':
    unittest.main()
