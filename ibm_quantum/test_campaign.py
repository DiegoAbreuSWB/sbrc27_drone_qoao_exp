import unittest
import numpy as np
from qiskit.quantum_info import Statevector
import campaign
import run_ibm


class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=campaign.ROOT/'runs/replication_coupled'
        cls.manifest=campaign.check(cls.folder)
        cls.plan=campaign.load(cls.folder/'plan.json')

    def test_preregistered_counts_and_shot_budget(self):
        self.assertEqual(len(self.plan),21)
        self.assertEqual(sum(r['kind']=='coupled_v2' for r in self.plan),9)
        self.assertEqual(self.manifest['planned_shots'],172032)

    def test_frozen_ideal_results_match_circuits(self):
        for row in self.plan:
            model=campaign.as_model(row['payload'] or row)
            probs=Statevector.from_instruction(run_ibm.circuit(model,row['gammas'],row['betas'])).probabilities_dict()
            measured=campaign.measure(row,probs)
            self.assertAlmostEqual(measured['p_optimal'],row['ideal']['p_optimal'],places=10)
            if row['kind']=='coupled_v2':
                self.assertGreaterEqual(measured['p_feasible_within_1pct']+1e-10,measured['p_optimal'])
                self.assertLessEqual(measured['p_feasible_within_1pct'],measured['full_schedule_feasible_probability']+1e-10)

    def test_exact_ground_state_passes_feasibility_and_quality(self):
        row=next(r for r in self.plan if r['kind']=='coupled_v2')
        payload=row['payload'];n=row['qubits']
        values=[campaign.binary_cost(payload,[(i>>q)&1 for q in range(n)]) for i in range(1<<n)]
        key=format(int(np.argmin(values)),f'0{n}b')
        result=campaign.measure(row,{key:1.})
        self.assertEqual(result['p_optimal'],1.)
        self.assertEqual(result['p_feasible_within_1pct'],1.)
        self.assertEqual(result['full_schedule_feasible_probability'],1.)


if __name__=='__main__':unittest.main()
