import unittest
import numpy as np
from qiskit.quantum_info import Statevector,state_fidelity
from model import *
from algorithms import circuit,state,exact_milp,sdp_rounding


class ChannelTests(unittest.TestCase):
    def setUp(self):
        self.data=scenario('clustered',6,8000000)
        self.model=build_model(self.data,0,np.arange(6)%2)

    def test_qubo_equals_physical_inverse_sinr_and_switching(self):
        values=all_energies(self.model)
        for i,x in enumerate(bits_table(6)):
            measured=physical_metrics(self.data,0,self.model,x)
            expected=measured['weighted_inverse_sinr']+self.model.switching@(x!=self.model.previous)
            self.assertAlmostEqual(values[i],expected,places=8)

    def test_fast_simulator_matches_qiskit_for_both_mixers(self):
        for initial in [None,self.model.previous]:
            for depth in [1,2,3]:
                g=[.31]*depth;b=[-.24]*depth
                actual=Statevector.from_instruction(circuit(self.model,g,b,start=initial))
                expected=Statevector(state(self.model,g,b,start=initial))
                self.assertAlmostEqual(state_fidelity(actual,expected),1.,places=10)

    def test_exact_milp_matches_enumeration(self):
        answer=exact_milp(self.model)
        self.assertEqual(answer['status'],'OPTIMAL')
        self.assertAlmostEqual(answer['cost'],all_energies(self.model).min(),places=7)

    def test_refinement_map_matches_direct_local_search(self):
        values=all_energies(self.model);mapping=local_refinement_map(values,6)
        for i,x in enumerate(bits_table(6)):
            best,_=local_search(self.model,x)
            self.assertAlmostEqual(self.model.cost(best),values[mapping[i]],places=7)

    def test_no_switching_has_channel_complement_symmetry(self):
        self.model.switching[:]=0
        for x in bits_table(6):self.assertAlmostEqual(self.model.cost(x),self.model.cost(1-x),places=8)

    def test_scenarios_deterministic_and_previous_is_not_mutated(self):
        self.assertEqual(self.data,scenario('clustered',6,8000000))
        previous=self.model.previous.copy()
        local_search(self.model,previous)
        np.testing.assert_array_equal(previous,self.model.previous)
        self.assertGreater(np.linalg.norm(np.array(self.data['transmitter_snapshots'][2])-
                                          np.array(self.data['transmitter_snapshots'][1])),0)

    def test_vectorized_qos_matches_independent_scalar_metrics(self):
        arrays=physical_arrays(self.data,0,self.model)
        for index in [0,1,7,63]:
            actual=physical_metrics(self.data,0,self.model,bits_table(6)[index])
            for key,values in arrays.items():self.assertAlmostEqual(values[index],actual[key],places=8)

    def test_stable_sdp_rounding_returns_a_valid_discrete_candidate(self):
        x,info=sdp_rounding(self.model,17,rounds=32)
        self.assertEqual(set(np.unique(x))-{0,1},set())
        self.assertGreaterEqual(self.model.cost(x),all_energies(self.model).min()-1e-7)
        self.assertIn(info['sdp_status'],['optimal','optimal_inaccurate'])


if __name__=='__main__':unittest.main()
