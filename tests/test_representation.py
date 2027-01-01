"""Tests for representation_study (T04).  Run:  python -m unittest tests.test_representation -v
(from the repository root) or  python tests/test_representation.py
"""
import csv
import inspect
import itertools
import os
import sys
import unittest
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'representation_study'))

import numpy as np  # noqa: E402

import candidates as cg  # noqa: E402
import qaoa_sim as qs  # noqa: E402
from instances import TEST_SEED0, Instance, block_exact  # noqa: E402
from lns import SolverConfig, run_lns  # noqa: E402
from metrics import network_metrics  # noqa: E402
from qubo_encodings import ENCODINGS, BlockProblem, EncodedBlock, bits_per_task  # noqa: E402


def small(n, offset=0):
    return Instance(n, TEST_SEED0 + 100 * n + offset)


class TestEncodings(unittest.TestCase):
    def _check_block(self, inst, block, cand, current, enc):
        bp = BlockProblem(inst, block, cand, current)
        eb = EncodedBlock.build(bp, enc)
        self.assertEqual(eb.nq, sum(bits_per_task(enc, k) for k in bp.k))
        E = eb.energy_table()
        # (a) ground state of the encoding == exact restricted optimum (HiGHS) == choice enumeration
        if len(block) == inst.n:
            milp = inst.restricted_optimum({i: cand[i] for i in range(inst.n)})['cost']
        else:
            milp = block_exact(inst, block, cand, current)[1]
        enum, _ = bp.enumerate_optimum()
        self.assertAlmostEqual(E.min(), milp, places=6)
        self.assertAlmostEqual(enum, milp, places=6)
        g = int(np.argmin(E))
        ch = eb.decode([g])[0]
        self.assertTrue(ch.min() >= 0)
        self.assertTrue(bp.block_feasible(tuple(ch)))
        self.assertTrue(inst.is_feasible(bp.assignment(tuple(ch))))
        self.assertAlmostEqual(inst.schedule_cost(bp.assignment(tuple(ch))), milp, places=6)
        # (b) every invalid or infeasible bit string lies strictly above the incumbent
        idx = np.arange(1 << eb.nq)
        dec = eb.decode(idx)
        valid = np.all(dec >= 0, axis=1)
        feas = np.array([v and bp.block_feasible(tuple(row)) for v, row in zip(valid, dec)])
        self.assertTrue(np.all(E[~feas] > bp.C_inc))
        # (c) on valid codes the PUBO equals the exact choice energy; decode(encode) = identity
        for i in np.flatnonzero(valid)[:400]:
            self.assertAlmostEqual(E[i], bp.true_energy(tuple(dec[i])), places=6)
        for ch in itertools.islice(bp.all_choices(), 200):
            self.assertEqual(tuple(eb.decode([eb.encode(ch)])[0]), ch)
        # (d) PUBO evaluated on samples equals the table
        some = np.random.default_rng(0).integers(0, 1 << eb.nq, 50)
        np.testing.assert_allclose(eb.energy_of_indices(some), E[some])
        # (e) Ising form reproduces the energies
        h = eb.ising()
        z = 1 - 2 * ((idx[:, None] >> np.arange(eb.nq)) & 1)
        Eis = np.full(len(idx), h.get(frozenset(), 0.0))
        for key, v in h.items():
            if key:
                Eis += v * np.prod(z[:, sorted(key)], axis=1)
        np.testing.assert_allclose(Eis, E, atol=1e-6)
        return eb

    def test_whole_problem_ground_state_equals_restricted_milp(self):
        for n, offset in ((4, 0), (5, 1)):
            inst = small(n, offset)
            for k in (2, 3, 4):
                for gen in ('cost_ga', 'lp_pa'):
                    cand = cg.static_candidates(inst, gen, k)
                    start = cg.anchor(inst, cg.parse(gen)[2])
                    for enc in ENCODINGS:
                        if n * bits_per_task(enc, k) > 16:
                            continue
                        with self.subTest(n=n, k=k, gen=gen, enc=enc):
                            self._check_block(inst, list(range(n)), cand, start, enc)
            cand = cg.static_candidates(inst, 'v2', 2)
            for enc in ENCODINGS:
                self._check_block(inst, list(range(n)), cand, dict(inst.greedy_arrival), enc)

    def test_block_ground_state_equals_block_milp(self):
        inst = small(16, 2)
        rng = np.random.default_rng(5)
        for k in (2, 3, 4):
            for gen in ('cost_pa', 'lp_ga'):
                cand = cg.static_candidates(inst, gen, k)
                cur = cg.anchor(inst, cg.parse(gen)[2])
                for enc in ENCODINGS:
                    T = max(2, 12 // bits_per_task(enc, k))
                    for _ in range(2):
                        block = sorted(rng.choice(inst.n, T, replace=False).tolist())
                        with self.subTest(k=k, gen=gen, enc=enc, block=block):
                            self._check_block(inst, block, cand, cur, enc)

    def test_binary_k2_reproduces_frozen_v2_qubo(self):
        inst = small(8, 3)
        bp = BlockProblem(inst, list(range(8)), cg.static_candidates(inst, 'v2', 2), dict(inst.greedy_arrival),
                          penalty_override=inst.payload['penalty'])
        eb = EncodedBlock.build(bp, 'binary')
        self.assertAlmostEqual(eb.terms.get(frozenset(), 0.0), inst.payload['constant'], places=6)
        for i, v in enumerate(inst.payload['linear']):
            self.assertAlmostEqual(eb.terms.get(frozenset([i]), 0.0), v, places=6)
        quad = {frozenset([i, j]): v for i, j, v in inst.payload['quadratic']}
        mine = {k: v for k, v in eb.terms.items() if len(k) == 2}
        self.assertEqual(set(quad), set(mine))
        for key in quad:
            self.assertAlmostEqual(quad[key], mine[key], places=6)

    def test_domainwall_equals_binary_at_k2(self):
        inst = small(6, 4)
        cand = cg.static_candidates(inst, 'cost_pa', 2)
        bp = BlockProblem(inst, list(range(6)), cand, cg.anchor(inst, 'pa'))
        a, b = EncodedBlock.build(bp, 'binary'), EncodedBlock.build(bp, 'domainwall')
        self.assertEqual(a.terms.keys(), b.terms.keys())
        for key in a.terms:
            self.assertAlmostEqual(a.terms[key], b.terms[key])


class TestCandidatesAndLNS(unittest.TestCase):
    def test_candidate_sets(self):
        inst = small(16, 5)
        for gen in cg.HEURISTIC_STATIC:
            for k in (2, 3, 4):
                cand = cg.static_candidates(inst, gen, k)
                anc = cg.anchor(inst, cg.parse(gen)[2])
                for i in range(inst.n):
                    self.assertEqual(len(cand[i]), k)
                    self.assertEqual(len(set(cand[i])), k)
                    self.assertEqual(cand[i][0], anc[i])
        v2 = cg.static_candidates(inst, 'v2', 2)
        self.assertEqual(v2, {i: [tuple(o) for o in opts] for i, opts in enumerate(inst.payload['options'])})
        G = cg.IteratedGenerator(inst, 'expand_lp_pa', 3)
        cur = G.start()
        first = G.candidates(cur)
        second = G.candidates(cur)
        for i in range(inst.n):
            self.assertTrue(set(first[i][1:]).isdisjoint(second[i][1:]) or len(inst.options[i]) < 5)

    def test_lns_feasible_monotone_and_bounded_by_restricted(self):
        inst = small(16, 6)
        cand = cg.static_candidates(inst, 'lp_pa', 3)
        start = cg.anchor(inst, 'pa')
        R = inst.restricted_optimum(cand)['cost']
        for cfg in (SolverConfig('exact'), SolverConfig('lr', 'binary', False, shots=64, p=2, delta=0.5),
                    SolverConfig('uniform', 'onehot', True, shots=64), SolverConfig('randassign', None, True, shots=64)):
            final, hist, tot = run_lns(inst, start, lambda c, p: cand, 4, 2, cfg, np.random.SeedSequence(1))
            self.assertTrue(inst.is_feasible(final))
            self.assertTrue(all(b <= a + 1e-9 for a, b in zip(hist, hist[1:])))
            self.assertGreaterEqual(hist[-1], R - 1e-6)

    def test_metrics(self):
        inst = small(16, 7)
        opt = inst.full_optimum['assignment']
        m = network_metrics(inst, opt)
        self.assertEqual(m['served_tasks'], 16)
        viol = sum(1 for t in inst.tasks if not inst.costs[(t.id, *opt[t.id])]['deadline_ok'])
        self.assertEqual(m['deadline_violations'], viol)
        self.assertAlmostEqual(m['cost'], inst.full_optimum['cost'])
        self.assertLessEqual(m['latency_mean_slots'], m['latency_p95_slots'] + 1e-9)


class TestQAOA(unittest.TestCase):
    def _block(self, enc, k, T=3):
        inst = small(16, 8)
        cand = cg.static_candidates(inst, 'lp_pa', k)
        bp = BlockProblem(inst, list(range(T)), cand, cg.anchor(inst, 'pa'))
        return bp, EncodedBlock.build(bp, enc)

    def test_numpy_statevector_matches_qiskit_circuit(self):
        from qiskit.quantum_info import Statevector
        import circuits
        for enc, k in (('onehot', 2), ('binary', 4), ('binary', 3), ('domainwall', 3)):
            bp, eb = self._block(enc, k, T=3 if enc != 'onehot' else 4)
            g, b = [0.3, -0.7], [-0.4, 0.2]
            sc = eb.scale()
            p_np = qs.probabilities((eb.energy_table() - bp.C_inc) / sc, eb.nq, g, b)
            p_q = Statevector(circuits.qaoa_circuit(eb, g, b, sc)).probabilities()
            self.assertLess(0.5 * np.abs(p_np - p_q).sum(), 1e-9, msg=f'{enc} k={k}')

    def test_lr_schedule_minimises(self):
        bp, eb = self._block('binary', 3, T=4)
        E = eb.energy_table()
        p = qs.probabilities((E - bp.C_inc) / eb.scale(), eb.nq, *qs.lr_angles(40, 1.0))
        opt = E <= E.min() + 1e-7
        self.assertGreater(p[opt].sum(), 10 * opt.mean())

    def test_training_is_shot_based(self):
        src = inspect.getsource(qs.train_cvar)
        self.assertNotIn('energy_table', src)
        self.assertNotIn('all_energies', src)
        bp, eb = self._block('binary', 2, T=6)
        Ehat = (eb.energy_table() - bp.C_inc) / eb.scale()
        calls = {'n': 0}

        def cost_fn(idx):
            calls['n'] += 1
            return eb.energy_of_indices(idx)
        tr = qs.train_cvar(Ehat, eb.nq, cost_fn, 1, 0.5, np.random.default_rng(1), shots=32, maxiter=10)
        self.assertEqual(calls['n'], tr['evaluations'])
        self.assertEqual(tr['training_shots'], 32 * tr['evaluations'])

    def test_compiled_circuit_avoids_inoperable_elements(self):
        import circuits
        t = circuits.operable_target()
        for name in t.operation_names:
            for q in t[name]:
                if q is None:
                    continue
                self.assertFalse(any(x in (72, 148) for x in q))
                self.assertNotEqual(tuple(sorted(q)), (32, 33))
        bp, eb = self._block('onehot', 2, T=4)
        g, b = qs.lr_angles(1, 0.5)
        isa = circuits.compile_isa(circuits.qaoa_circuit(eb, g, b, eb.scale(), measure=True))
        self.assertFalse(circuits.uses_inoperable(isa))
        phys = circuits.measured_physical(isa)
        p_isa = circuits.ideal_probs_isa(isa, phys)
        p_np = qs.probabilities((eb.energy_table() - bp.C_inc) / eb.scale(), eb.nq, g, b)
        self.assertLess(0.5 * np.abs(p_isa - p_np).sum(), 1e-6)


class TestFrozenReproduction(unittest.TestCase):
    def test_two_integration_cases_reproduce_frozen_references(self):
        path = REPO / 'effectiveness_study/results/offloading_integration/results.csv'
        with path.open(encoding='utf-8') as fh:
            rows = {(int(r['tasks']), int(r['seed'])): r for r in csv.DictReader(fh) if r['method'] == 'Exact block'}
        for n, seed in ((16, 9101600), (32, 9103205)):
            inst = Instance(n, seed)
            r = rows[(n, seed)]
            self.assertAlmostEqual(inst.full_optimum['cost'], float(r['full_reference']), places=6)
            R = inst.restricted_optimum(cg.static_candidates(inst, 'v2', 2))['cost']
            self.assertAlmostEqual(R, float(r['restricted_reference']), places=6)
            self.assertAlmostEqual(inst.schedule_cost(inst.greedy_arrival), float(r['initial_cost']), places=6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
