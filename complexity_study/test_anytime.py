import itertools
import unittest
from models import base
from stress_frontier import generate_packing
from anytime_solvers import solve_highs,solve_cp,solve_density,snapshots,Trace


class AnytimeTests(unittest.TestCase):
    def test_exact_solvers_match_enumeration_and_valid_bounds(self):
        ctx=generate_packing(4,23,.35,edges=2);tasks,f,c,cfg=ctx
        best=float('inf')
        for options in itertools.product(*(f[t.id] for t in tasks)):
            a={t.id:o for t,o in zip(tasks,options)}
            r=base.evaluate_assignment('brute',a,tasks,c,cfg)
            if r['edge_overflow']==0:best=min(best,r['total_cost'])
        for fn in [solve_highs,solve_cp]:
            tr,meta=fn(*ctx,2.)
            self.assertAlmostEqual(tr.best,best,places=6)
            self.assertLessEqual(tr.bound,best+1e-6)
            self.assertTrue(all(e['bound'] is None or e['bound']<=best+1e-6 for e in tr.events))

    def test_no_future_information_in_snapshots(self):
        trace=type('Fake',(),{})()
        trace.events=[{'time_s':.05,'cost':100,'bound':50},{'time_s':2,'cost':60,'bound':60}]
        curve=snapshots(trace,[.1,1,5])
        self.assertEqual(curve[0]['cost'],100)
        self.assertEqual(curve[1]['bound'],50)
        self.assertEqual(curve[2]['cost'],60)

    def test_specialized_heuristic_feasible_and_bound_valid(self):
        ctx=generate_packing(12,7,.65)
        tr,_=solve_density(*ctx,.2)
        self.assertIsNotNone(tr.assignment)
        self.assertLessEqual(tr.bound,tr.best+1e-6)
        r=base.evaluate_assignment('check',tr.assignment,ctx[0],ctx[2],ctx[3])
        self.assertEqual(r['edge_overflow'],0)


if __name__=='__main__':unittest.main()
