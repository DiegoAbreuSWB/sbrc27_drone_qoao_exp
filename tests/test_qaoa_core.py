"""Tests for qaoa_core (track TA1). Run from the repository root:

    python -m unittest -v tests/test_qaoa_core.py
"""
import inspect
import re
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from qaoa_core import legacy  # noqa: E402
from qaoa_core.problem import Problem, bits_table  # noqa: E402
from qaoa_core.sim import simulator_for, qiskit_circuit, QAOASimulator  # noqa: E402
from qaoa_core.backend import (SamplingBackend, CostOracle, ReadoutError, EnergyAccessError,  # noqa: E402
                               BudgetExceeded)
from qaoa_core import train as train_mod  # noqa: E402
from qaoa_core.train import (TrainConfig, train, make_starts, cvar_of_values, sample_objective,  # noqa: E402
                             interp_angles, linear_ramp, resize_angles)
from qaoa_core import variants  # noqa: E402
from qaoa_core.variants import canonicalize, transfer_median, rqaoa, correlations_from_counts  # noqa: E402
from qaoa_core.reference import train_exact_expectation, exact_correlations  # noqa: E402
from qaoa_core.metrics import evaluate_distribution  # noqa: E402
from qaoa_core.stats import holm, paired_test  # noqa: E402

ch = legacy.channel_model()
qa = legacy.channel_algorithms()


def channel_problem(family, n, seed, warm=True):
    data = ch.scenario(family, n, seed)
    train_m = ch.build_model(data, 0, np.arange(n) % 2)
    prev, _ = ch.local_search(train_m, np.arange(n) % 2)
    m = ch.build_model(data, 1, prev if warm else np.arange(n) % 2)
    return m, Problem.from_model(m, name=f'{family}_{n}_{seed}')


def random_qubo(n, seed, density=0.7):
    rng = np.random.default_rng(seed)
    quad = {(i, j): float(rng.normal()) for i in range(n) for j in range(i + 1, n) if rng.random() < density}
    return Problem(rng.normal(size=n), quad, float(rng.normal()), previous=rng.integers(0, 2, n))


def phase_aligned_maxdiff(a, b):
    ov = np.vdot(b, a)
    phase = ov / abs(ov)
    return float(np.max(np.abs(a - phase * b)))


class TestSimulator(unittest.TestCase):
    def test_matches_existing_algorithms_state(self):
        rng = np.random.default_rng(11)
        for family, n in [('spread', 3), ('clustered', 6), ('corridor', 8), ('crossing', 12)]:
            m, P = channel_problem(family, n, 4000 + n)
            self.assertTrue(np.array_equal(P.energies(), ch.all_energies(m)))
            e = ch.all_energies(m)
            for p in (1, 2, 3):
                g = rng.uniform(-3, 3, p)
                b = rng.uniform(-2, 2, p)
                for mixer, start in (('x', None), ('warm', m.previous)):
                    mine = simulator_for(P, mixer).state(g, b)
                    ref = qa.state(m, g, b, energies=e, start=start)
                    self.assertLess(np.max(np.abs(mine - ref)), 1e-9, (family, n, p, mixer))

    def test_warm_initial_state_matches_existing(self):
        m, P = channel_problem('spread', 6, 4100)
        mine = simulator_for(P, 'warm').initial_state()
        ref = qa.initial_state(6, m.previous)
        self.assertLess(np.max(np.abs(mine - ref)), 1e-12)

    def test_matches_qiskit_statevector(self):
        from qiskit.quantum_info import Statevector
        rng = np.random.default_rng(12)
        cases = [random_qubo(3, 1), random_qubo(5, 2), channel_problem('spread', 6, 4200)[1], random_qubo(8, 3)]
        for P in cases:
            for p in (1, 2, 3):
                g = rng.uniform(-2, 2, p)
                b = rng.uniform(-2, 2, p)
                for mixer in ('x', 'warm'):
                    mine = simulator_for(P, mixer, start=P.previous).state(g, b)
                    sv = Statevector.from_instruction(qiskit_circuit(P, g, b, mixer, start=P.previous)).data
                    self.assertGreater(abs(np.vdot(sv, mine)) ** 2, 1 - 1e-9)
                    self.assertLess(phase_aligned_maxdiff(mine, sv), 1e-9)

    def test_existing_qiskit_circuit_agrees(self):
        from qiskit.quantum_info import Statevector
        m, P = channel_problem('clustered', 6, 4300)
        g, b = [0.4, -1.2], [0.3, 0.8]
        for start in (None, m.previous):
            sv = Statevector.from_instruction(qa.circuit(m, g, b, start)).data
            mine = simulator_for(P, 'x' if start is None else 'warm').state(g, b)
            self.assertLess(phase_aligned_maxdiff(mine, sv), 1e-9)

    def test_xy_mixer_matches_qiskit_and_preserves_onehot(self):
        from qiskit.quantum_info import Statevector
        P = random_qubo(7, 5)
        groups = [[0, 1, 2], [3, 4], [5, 6]]
        bits = bits_table(7)
        feasible = np.all([bits[:, g].sum(axis=1) == 1 for g in groups], axis=0)
        for topo in ('ring', 'complete'):
            for start in (None, [0, 1, 0, 1, 0, 0, 1]):
                sim = simulator_for(P, 'xy', start=start, groups=groups, xy_topology=topo)
                g, b = [0.4, 1.1, -0.3], [0.7, 0.2, 0.5]
                mine = sim.state(g, b)
                qc = qiskit_circuit(P, g, b, 'xy', start=start, groups=groups, xy_topology=topo, include_initial=False)
                sv = Statevector(sim.initial_state()).evolve(qc).data
                self.assertLess(phase_aligned_maxdiff(mine, sv), 1e-9)
                qc2 = qiskit_circuit(P, g, b, 'xy', start=start, groups=groups, xy_topology=topo)
                sv2 = Statevector.from_instruction(qc2).data
                self.assertGreater(abs(np.vdot(sv2, mine)) ** 2, 1 - 1e-9)
                self.assertAlmostEqual(float((np.abs(mine) ** 2)[feasible].sum()), 1.0, places=12)
        # free (ungrouped) qubits get the X mixer
        sim = simulator_for(P, 'xy', groups=[[0, 1, 2]])
        mine = sim.state([0.3], [0.6])
        qc = qiskit_circuit(P, [0.3], [0.6], 'xy', groups=[[0, 1, 2]], include_initial=False)
        self.assertLess(phase_aligned_maxdiff(mine, Statevector(sim.initial_state()).evolve(qc).data), 1e-9)

    def test_large_n_supported(self):
        m, P = channel_problem('spread', 16, 4400)
        g, b = [0.2, 0.5], [0.4, -0.1]
        mine = simulator_for(P, 'x').state(g, b)
        ref = qa.state(m, g, b, energies=P.energies())
        self.assertLess(np.max(np.abs(mine - ref)), 1e-9)
        rng = np.random.default_rng(20)
        energies = rng.normal(size=1 << 20)
        sim = QAOASimulator(energies, scale=3.0, offset=0.0)
        psi = sim.state([0.3], [0.2])
        self.assertEqual(len(psi), 1 << 20)
        self.assertAlmostEqual(float(np.vdot(psi, psi).real), 1.0, places=9)
        with self.assertRaises(ValueError):
            QAOASimulator(np.zeros(1 << 21))


class TestProblem(unittest.TestCase):
    def test_cost_oracle_and_ising_roundtrip(self):
        for P in (random_qubo(6, 7), channel_problem('corridor', 8, 4500)[1]):
            idx = np.arange(1 << P.n)
            self.assertLess(np.max(np.abs(P.cost_of_indices(idx) - P.energies())), 1e-9)
            h, J, c = P.to_ising()
            Q = Problem.from_ising(h, J, c)
            self.assertLess(np.max(np.abs(Q.energies() - P.energies())), 1e-9)
            self.assertAlmostEqual(P.uniform_mean_energy(), float(P.energies().mean()), places=9)

    def test_offloading_plan_instance_decodes(self):
        hw = legacy.hardware()
        plan = hw.load(hw.H / 'plan.json')
        row = next(r for r in plan if r['problem'] == 'offloading')
        m = hw.decode(row)
        P = Problem.from_model(m)
        self.assertTrue(np.array_equal(P.energies(), ch.all_energies(m)))
        valid = hw.feasibility_mask(row['payload'])
        cases = {c['instance']: c for c in hw.load(hw.H / 'cases.json')}
        self.assertAlmostEqual(float(P.energies()[valid].min()), cases[row['instance']]['optimum'], places=9)


class TestTrainingNonCircular(unittest.TestCase):
    def test_train_module_never_references_energy_table(self):
        src = inspect.getsource(train_mod)
        self.assertIsNone(re.search(r'energ', src, re.IGNORECASE), 'train.py must not mention the energy table')
        self.assertNotIn('all_energies', src)
        for name in ('run_variant', 'select_lr_delta', 'rqaoa'):
            body = inspect.getsource(getattr(variants, name))
            self.assertNotIn('.energies(', body.replace('problem.energies()', ''), name)
            self.assertNotIn('all_energies', body)

    def test_backend_locked_during_training(self):
        _, P = channel_problem('spread', 6, 4600)
        backend = SamplingBackend(P)
        attempts = []

        def sneaky_cost(indices):
            try:
                _ = backend.energies
            except EnergyAccessError:
                attempts.append('blocked')
            return P.cost_of_indices(indices)

        cfg = TrainConfig(depth=1, max_evaluations=12)
        train(backend, sneaky_cost, cfg, make_starts(['ramp'], 1, np.random.default_rng(0)), seed=1)
        self.assertEqual(len(attempts), backend.circuit_evaluations)
        self.assertTrue(all(a == 'blocked' for a in attempts))
        _ = backend.energies   # unlocked again after training

    def test_training_works_with_backend_without_energy_table(self):
        class MockBackend:
            """Only sample(); returns counts from a fixed distribution peaked at state 5."""
            def __init__(self):
                self.calls = 0

            def sample(self, gammas, betas, shots, seed=None):
                self.calls += 1
                rng = np.random.default_rng(seed)
                p = np.full(16, 0.5 / 15)
                p[5] = 0.5
                c = rng.multinomial(shots, p)
                return {int(k): int(c[k]) for k in np.flatnonzero(c)}

        P = random_qubo(4, 8)
        mb = MockBackend()
        res = train(mb, CostOracle(P), TrainConfig(depth=2, max_evaluations=30),
                    make_starts(['ramp', 'random'], 2, np.random.default_rng(1)), seed=2)
        self.assertEqual(mb.calls, res.evaluations)
        self.assertFalse(hasattr(mb, 'energies'))


class TestEstimatorsAndBudget(unittest.TestCase):
    def test_cvar_estimator(self):
        rng = np.random.default_rng(3)
        values = rng.normal(size=40)
        weights = rng.integers(1, 6, 40).astype(float)
        expanded = np.sort(np.repeat(values, weights.astype(int)))
        N = len(expanded)
        for alpha in (0.1, 0.25, 0.5, 1.0):
            k = alpha * N
            fl = int(np.floor(k))
            brute = (expanded[:fl].sum() + (k - fl) * (expanded[fl] if fl < N else 0.0)) / k
            self.assertAlmostEqual(cvar_of_values(values, weights, alpha), brute, places=12)
        self.assertAlmostEqual(cvar_of_values(values, weights, 1.0), float(values @ weights / weights.sum()), places=12)
        a = [cvar_of_values(values, weights, al) for al in (0.05, 0.1, 0.25, 0.5, 1.0)]
        self.assertTrue(all(x <= y + 1e-12 for x, y in zip(a, a[1:])))
        P = random_qubo(5, 9)
        counts = {3: 10, 7: 5, 12: 1}
        mean, best, best_idx = sample_objective(counts, P.cost_of_indices, 'mean')
        vals = P.cost_of_indices([3, 7, 12])
        self.assertAlmostEqual(mean, float((vals * np.array([10, 5, 1])).sum() / 16), places=12)
        self.assertAlmostEqual(best, float(vals.min()), places=12)

    def test_budget_accounting(self):
        _, P = channel_problem('clustered', 6, 4700)
        for optimizer in ('cobyla', 'spsa'):
            for budget, k in ((60, 3), (40, 1), (120, 3)):
                backend = SamplingBackend(P)
                cfg = TrainConfig(depth=2, optimizer=optimizer, shots=64, max_evaluations=budget)
                starts = make_starts(['ramp', 'random', 'random'][:k], 2, np.random.default_rng(4))
                res = train(backend, CostOracle(P), cfg, starts, seed=5)
                self.assertLessEqual(res.evaluations, budget)
                self.assertGreaterEqual(res.evaluations, budget - 2 * k * 3)   # spends (almost) all of it
                self.assertEqual(backend.circuit_evaluations, res.evaluations)
                self.assertEqual(backend.shots_used, res.evaluations * 64)
                self.assertEqual(res.shots, backend.shots_used)
        hard = SamplingBackend(P, max_evaluations=3)
        for _ in range(3):
            hard.sample([0.1], [0.2], 10, seed=1)
        with self.assertRaises(BudgetExceeded):
            hard.sample([0.1], [0.2], 10, seed=1)
        hs = SamplingBackend(P, max_shots=25)
        hs.sample([0.1], [0.2], 20, seed=1)
        with self.assertRaises(BudgetExceeded):
            hs.sample([0.1], [0.2], 10, seed=1)

    def test_sampling_and_readout(self):
        _, P = channel_problem('spread', 6, 4800)
        b = SamplingBackend(P)
        counts = b.sample([0.3], [0.4], 5000, seed=7)
        self.assertEqual(sum(counts.values()), 5000)
        self.assertEqual(b.usage(), {'circuit_evaluations': 1, 'shots': 5000})
        self.assertEqual(counts, SamplingBackend(P).sample([0.3], [0.4], 5000, seed=7))   # deterministic seed
        bs = b.sample_bitstrings([0.3], [0.4], 100, seed=7)
        self.assertTrue(all(len(k) == 6 for k in bs))
        # warm start at the incumbent with eps=0 and beta=0 gives the incumbent deterministically
        bw = SamplingBackend(P, mixer='warm', epsilon=0.0, readout=ReadoutError.uniform(6, 1.0, 1.0))
        c = bw.sample([0.0], [0.0], 50, seed=1)
        inc = int(sum(int(v) << q for q, v in enumerate(P.previous)))
        self.assertEqual(c, {inc ^ 0b111111: 50})            # every bit flipped
        br = SamplingBackend(P, mixer='warm', epsilon=0.0, readout=ReadoutError.uniform(6, 0.1, 0.1))
        c = br.sample([0.0], [0.0], 20000, seed=2)
        flips = sum(v * bin(k ^ inc).count('1') for k, v in c.items()) / (20000 * 6)
        self.assertAlmostEqual(flips, 0.1, delta=0.01)


class TestAnglesAndVariants(unittest.TestCase):
    def test_ramp_interp_resize(self):
        g, b = linear_ramp(4, 1.0, -0.8)
        np.testing.assert_allclose(g, [0.25, 0.5, 0.75, 1.0])
        np.testing.assert_allclose(b, [-0.8, -0.6, -0.4, -0.2])
        g2, b2 = interp_angles([0.7], [0.3])
        np.testing.assert_allclose(g2, [0.7, 0.7])
        np.testing.assert_allclose(b2, [0.3, 0.3])
        g3, _ = interp_angles([1.0, 2.0], [0.0, 0.0])
        np.testing.assert_allclose(g3, [1.0, 1.5, 2.0])
        g4, b4 = resize_angles([1.0, 2.0, 3.0], [0.1, 0.2, 0.3], 1)
        self.assertEqual(len(g4), 1)

    def test_canonicalization_preserves_distribution(self):
        _, P = channel_problem('crossing', 6, 4900)
        rng = np.random.default_rng(13)
        for mixer in ('x', 'warm'):
            sim = simulator_for(P, mixer)
            for _ in range(5):
                g = rng.uniform(-4, 4, 3)
                b = rng.uniform(-4, 4, 3)
                cg, cb = canonicalize(g, b, mixer)
                self.assertGreaterEqual(cg.sum(), 0)
                self.assertTrue(np.all((cb > -np.pi / 2) & (cb <= np.pi / 2 + 1e-12)))
                np.testing.assert_allclose(sim.probabilities(g, b), sim.probabilities(cg, cb), atol=1e-10)
        mg, mb = transfer_median([([1.0], [0.2]), ([-2.0], [-0.4]), ([3.0], [0.3])])
        np.testing.assert_allclose(mg, [2.0])
        np.testing.assert_allclose(mb, [0.3])

    def test_rqaoa_exact_when_nc_at_least_n(self):
        for seed in range(4):
            P = random_qubo(6, 100 + seed)
            res = rqaoa(P, n_c=6, seed=seed)
            self.assertAlmostEqual(res.cost, float(P.energies().min()), places=9)
            self.assertEqual(res.evaluations, 0)
            self.assertEqual(res.shots, 0)
        _, C = channel_problem('spread', 8, 5000)
        res = rqaoa(C, n_c=10, seed=1)
        self.assertAlmostEqual(res.cost, float(C.energies().min()), places=9)

    def test_rqaoa_elimination_is_consistent(self):
        """Every reduced Ising model equals the original energy on the constrained subspace."""
        rng = np.random.default_rng(14)
        P = random_qubo(6, 200)
        h, J, c = P.to_ising()
        full = P.energies()
        bits = bits_table(6)
        z = 1 - 2 * bits.astype(int)
        for choice in [(0.9, 0, 1, 4, -0.9), (0.8, 0, 0, 2, 0.8), (0.7, 1, 3, -1, -0.7), (0.7, 1, 0, -1, 0.5)]:
            h2, J2, c2, kept, rule = variants._eliminate(h, J, c, choice)
            kind, i, j, s = rule
            red = Problem.from_ising(h2, J2, c2).energies()
            for k in range(1 << 6):
                ok = (z[k, j] == s * z[k, i]) if kind == 'pair' else (z[k, i] == s)
                if not ok:
                    continue
                sub = [int(bits[k, q]) for q in kept]
                kk = int(sum(b << t for t, b in enumerate(sub)))
                self.assertAlmostEqual(red[kk], full[k], places=9)
        _ = rng

    def test_rqaoa_runs_with_shots_and_counts_budget(self):
        _, C = channel_problem('clustered', 8, 5100)
        res = rqaoa(C, n_c=3, seed=3, shots=128, max_evaluations=12, corr_shots=512)
        steps = 8 - 3
        self.assertEqual(len(res.steps), steps)
        self.assertLessEqual(res.evaluations, steps * (12 + 1))
        self.assertEqual(len(res.bits), 8)
        self.assertAlmostEqual(res.cost, C.cost_of_bits(res.bits), places=9)
        self.assertGreaterEqual(res.cost, float(C.energies().min()) - 1e-9)

    def test_correlations_from_counts(self):
        _, C = channel_problem('spread', 6, 5200)
        g, b = [0.5], [0.3]
        single, pair = exact_correlations(C, g, b)
        counts = SamplingBackend(C).sample(g, b, 200000, seed=4)
        s2, p2 = correlations_from_counts(counts, 6)
        self.assertLess(np.max(np.abs(single - s2)), 0.02)
        self.assertLess(np.max(np.abs(pair - p2)), 0.02)

    def test_exact_reference_is_labelled_circular(self):
        _, C = channel_problem('spread', 6, 5300)
        res = train_exact_expectation(C, TrainConfig(depth=1, max_evaluations=20),
                                      make_starts(['ramp', 'random'], 1, np.random.default_rng(0)))
        self.assertIn('CIRCULAR', res.config['oracle'])
        self.assertEqual(res.shots, 0)
        self.assertLessEqual(res.evaluations, 20)


class TestMetricsAndStats(unittest.TestCase):
    def test_metrics(self):
        _, C = channel_problem('spread', 6, 5400)
        e = C.energies()
        ref = float(e.min())
        delta = np.zeros_like(e)
        delta[int(np.argmin(e))] = 1.0
        m = evaluate_distribution(delta, e, None, ref)
        self.assertAlmostEqual(m['p_opt'], 1.0)
        self.assertAlmostEqual(m['approx_ratio'], 1.0)
        self.assertAlmostEqual(m['bestof16_expected_gap_pct'], 0.0)
        uni = np.full(len(e), 1 / len(e))
        mu = evaluate_distribution(uni, e, None, ref)
        n_opt = int(np.sum(e <= ref + 1e-7))
        self.assertAlmostEqual(mu['p_opt'], n_opt / len(e))
        self.assertAlmostEqual(mu['bestof64_p_opt'], 1 - (1 - n_opt / len(e)) ** 64)
        rmap = ch.local_refinement_map(e, 6)
        mr = evaluate_distribution(uni, e, None, ref, refine_map=rmap)
        self.assertGreaterEqual(mr['p_opt'], mu['p_opt'])
        valid = np.zeros(len(e), bool)
        valid[::2] = True
        mv = evaluate_distribution(uni, e, valid, float(e[valid].min()))
        self.assertAlmostEqual(mv['p_feasible'], 0.5)

    def test_stats(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03, np.nan]), [0.03, 0.06, 0.06, np.nan])
        r = paired_test([1, 2, 3], [1, 2, 3], seed=0)
        self.assertEqual(r['p_value'], 1.0)
        self.assertEqual(r['ties'], 3)
        r = paired_test(np.arange(10) + 1.0, np.zeros(10), seed=0)
        self.assertEqual(r['wins'], 10)
        self.assertAlmostEqual(r['rank_biserial'], 1.0)
        self.assertLess(r['p_value'], 0.01)


if __name__ == '__main__':
    unittest.main()
