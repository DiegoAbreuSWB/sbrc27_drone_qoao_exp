import itertools
import unittest
import subprocess
import os
import sys
import numpy as np
from models import *


class ModelTests(unittest.TestCase):
    def test_flow_matches_complete_enumeration(self):
        # Includes negative costs and a genuinely shared edge cell.
        tasks=[base.Task(i,str(i),0,0,2,1,'normal',0,0) for i in range(3)]
        cfg={'slots':2,'edge_count':1,'edge_capacity':1,'local_capacity':1}
        f={i:[('local',0),('edge_0',0),('cloud',0)] for i in range(3)}
        c={(i,d,s):{'objective':float((i+1)*{'local':-3,'edge_0':-5,'cloud':2}[d]),
                    'duration':1,'deadline_ok':True} for i in range(3) for d,s in f[i]}
        candidates=[]
        for opts in itertools.product(*(f[i] for i in range(3))):
            result=base.evaluate_assignment('brute',dict(enumerate(opts)),tasks,c,cfg)
            if result['local_overflow']==result['edge_overflow']==0:
                candidates.append(result['total_cost'])
        for method in ['flow','milp']:
            result=solve_exact(tasks,f,c,cfg,method)
            self.assertEqual(result['status'],'OPTIMAL')
            self.assertAlmostEqual(result['cost'],min(candidates))

    def test_flow_rejects_nonunit_model(self):
        for family in ['duration','demand','joint']:
            t,f,c,cfg=generate(8,family,'high',11)
            with self.assertRaises(ValueError):solve_exact(t,f,c,cfg,'flow')

    def test_tighter_capacity_cannot_improve_exact_objective(self):
        values=[]
        for level in ['low','medium','high']:
            t,f,c,cfg=generate(8,'joint',level,23)
            r=solve_exact(t,f,c,cfg,'milp')
            self.assertEqual(r['status'],'OPTIMAL');values.append(r['cost'])
        self.assertLessEqual(values[0],values[1]+1e-6)
        self.assertLessEqual(values[1],values[2]+1e-6)

    def test_coupled_qubo_energy_matches_direct_pair_overlaps(self):
        model,(tasks,_,costs,cfg)=coupled_instance(8,17)
        for bits in itertools.product([0,1],repeat=8):
            assignment=binary_assignment(model,bits)
            load={}
            raw=0.
            for task in tasks:
                o=assignment[task.id];entry=costs[(task.id,*o)];raw+=entry['objective']
                for cell in cells(task,o,entry):load[cell]=load.get(cell,0)+1
            expected=raw+model['penalty']*sum(k*(k-1)/2 for k in load.values())
            self.assertAlmostEqual(binary_cost(model,bits),expected,places=6)

    def test_coupled_ground_state_is_feasible_and_agrees_with_milp(self):
        for seed in [3,17,42]:
            model,ctx=coupled_instance(8,seed)
            cost,bits=exhaustive_binary(model)
            exact=solve_binary(model,ctx)
            self.assertAlmostEqual(cost,exact['cost'])
            t,_,c,cfg=ctx
            r=base.evaluate_assignment('brute',binary_assignment(model,bits),t,c,cfg)
            self.assertEqual(r['edge_overflow']+r['local_overflow'],0)

    def test_deterministic_coefficients_and_components(self):
        a,_=coupled_instance(12,18);b,_=coupled_instance(12,18)
        self.assertEqual(a,b)
        self.assertEqual(sum(a['component_sizes']),12)
        self.assertGreater(a['largest_component'],2)

    def test_packing_subfamily_matches_enumeration(self):
        from stress_frontier import generate_packing
        tasks,f,c,cfg=generate_packing(4,12,.35,edges=2)
        best=float('inf')
        for opts in itertools.product(*(f[t.id] for t in tasks)):
            assignment={t.id:o for t,o in zip(tasks,opts)}
            r=base.evaluate_assignment('brute',assignment,tasks,c,cfg)
            if r['edge_overflow']==r['local_overflow']==0:best=min(best,r['total_cost'])
        r=solve_exact(tasks,f,c,cfg,'milp')
        self.assertAlmostEqual(best,r['cost'])

    def test_qaoa_feasibility_mask_matches_schedule_checker(self):
        from simulate_coupled import feasibility_mask
        model,(tasks,_,costs,cfg)=coupled_instance(8,17)
        mask=feasibility_mask(model)
        for index in range(256):
            bits=[(index>>i)&1 for i in range(8)]
            r=base.evaluate_assignment('direct',binary_assignment(model,bits),tasks,costs,cfg)
            self.assertEqual(bool(mask[index]),r['edge_overflow']==r['local_overflow']==0)

    def test_coefficients_are_stable_between_python_processes(self):
        script=('import json,hashlib; from models import coupled_instance; '
                'm,_=coupled_instance(12,18); '
                'print(hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest())')
        outputs=[]
        for seed in ['7','99']:
            env=dict(os.environ,PYTHONHASHSEED=seed)
            outputs.append(subprocess.check_output([sys.executable,'-c',script],cwd=ROOT,env=env,text=True).strip())
        self.assertEqual(outputs[0],outputs[1])


if __name__=='__main__':unittest.main()
