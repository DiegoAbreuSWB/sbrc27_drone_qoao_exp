"""Offline checks. No credentials, network calls or QPU jobs."""
import unittest
from unittest.mock import patch
import numpy as np
from qiskit.quantum_info import Statevector, Operator
from qiskit.primitives import StatevectorSampler
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from qiskit.transpiler import generate_preset_pass_manager
import run_ibm as app


class LocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.item = {'scenario': 'tiny_exact', 'seed': 50000, 'qubits': 2, 'id': 'test'}
        *_, cls.model = app.reconstruct(cls.item)
        assert cls.model.qubits == 2

    def test_cost_unitary_matches_qubo_up_to_global_phase(self):
        # After H, no mixer: amplitudes must encode exp(-i gamma C/scale).
        gamma = .731
        energies = app.energy_array(self.model)
        scale = max(1., *abs(self.model.linear), *(abs(v) for v in self.model.quadratic.values()))
        state = Statevector.from_instruction(app.circuit(self.model, [gamma], [0])).data
        relative = state / state[0]
        expected = np.exp(-1j*gamma*(energies-energies[0])/scale)
        np.testing.assert_allclose(relative, expected, atol=1e-10)

    def test_bit_order_and_exact_optimum(self):
        e = app.energy_array(self.model)
        key = format(int(e.argmin()), '02b')
        result = app.metrics(self.item, {key: 1.})
        self.assertAlmostEqual(result['p_optimal'], 1.)
        self.assertAlmostEqual(result['expected_compact_cost'], float(e.min()))
        self.assertAlmostEqual(result['normalized_gap'], 0.)

    def test_counts_register_matches_ibm_sampler(self):
        qc = app.circuit(self.model, [.2], [.3], measured=True)
        pub = StatevectorSampler(seed=4).run([qc], shots=64).result()[0]
        self.assertEqual(sum(pub.data.meas.get_counts().values()), 64)

    def test_transpilation_keeps_two_logical_measurements(self):
        qc = app.circuit(self.model, [.2], [.3], measured=True)
        isa = generate_preset_pass_manager(backend=FakeManilaV2(), optimization_level=3,
                                           seed_transpiler=1).run(qc)
        self.assertEqual(isa.num_clbits, 2)
        self.assertEqual(isa.count_ops()['measure'], 2)

    def test_optimizer_never_worse_than_uniform_for_pilot(self):
        cfg = {'seed': 1, 'optimizer_starts': 2, 'optimizer_maxiter': 50}
        for p in [1, 2, 3]:
            g, b, nfev = app.optimize(self.model, p, cfg)
            expected = Statevector.from_instruction(app.circuit(self.model, g, b)).probabilities() @ app.energy_array(self.model)
            self.assertLessEqual(expected, float(app.energy_array(self.model).mean()) + 1e-8)
            self.assertGreater(nfev, 0)


if __name__ == '__main__':
    unittest.main()
