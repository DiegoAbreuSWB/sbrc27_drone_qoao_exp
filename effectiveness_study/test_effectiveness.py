import unittest
from campaign import *
class Correctness(unittest.TestCase):
    def test_conditioned_qubo_equals_original(self):
        rng=np.random.default_rng(77);n=9;p={'linear':rng.normal(size=n).tolist(),'constant':3.,'quadratic':[[i,j,float(rng.normal())] for i in range(n) for j in range(i+1,n)]}
        fixed=rng.integers(0,2,n);active=[1,3,4,7];m=restrict(p,fixed,active)
        for bits in ch.bits_table(4):
            full=fixed.copy();full[active]=bits
            expected=p['constant']+np.dot(p['linear'],full)+sum(v*full[i]*full[j] for i,j,v in p['quadratic'])
            self.assertAlmostEqual(m.cost(bits),expected,places=10)
    def test_order_statistics_match_enumerated_draws(self):
        from itertools import product
        e=np.array([1.,2.,4.,9.]);p=np.array([.2,.3,.4,.1]);valid=np.array([True,True,False,False])
        # Independent exact enumeration for K=2, including failure outcomes.
        total=0;hit=0
        for i,j in product(range(4),repeat=2):
            q=p[i]*p[j];good=[e[x] for x in [i,j] if valid[x]]
            if good:total+=q*min(good);hit+=q
        cum=np.array([.2,.5]);win=np.diff(np.r_[0,1-(1-cum)**2]);expected=np.array([1,2])@win/(1-(1-.5)**2)
        self.assertAlmostEqual(expected,total/hit)
        results=budget_metrics(e,valid,p,1.,{})
        r=next(x for x in results if x['budget']==16 and x['gap_pct']==0)
        self.assertAlmostEqual(r['p_at_least_one_quality'],1-.8**16)
    def test_sparse_nonnegative_error_bound(self):
        from channels import sparse_model
        m=ch.build_model(ch.scenario('clustered',6,332),1,np.arange(6)%2);sm,d=sparse_model(m,.9)
        delta=ch.all_energies(m)-ch.all_energies(sm)
        self.assertGreaterEqual(delta.min(),-1e-10);self.assertLessEqual(delta.max(),d+1e-10)
    def test_continuous_trajectory_motion(self):
        from channels import long_trajectory
        data=long_trajectory('spread',9200000);positions=np.array(data['transmitter_snapshots']);v=np.diff(positions[:,:,:2],axis=0)/2
        self.assertLessEqual(np.linalg.norm(v,axis=2).max(),10+1e-10)
        self.assertLessEqual(np.linalg.norm(np.diff(np.concatenate([np.zeros((1,8,2)),v]),axis=0)/2,axis=2).max(),.5+1e-10)
if __name__=='__main__':unittest.main()
