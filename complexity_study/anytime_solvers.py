"""Single-threaded, end-to-end anytime traces with independently checked incumbents."""
from __future__ import annotations
import math
import time
import random
import warnings
import numpy as np
from scipy.sparse import vstack
from scipy.optimize import linprog,OptimizeWarning
import highspy
from ortools.sat.python import cp_model
from models import base,matrix_model,cells,capacity


class Trace:
    def __init__(self,tasks,feasible,costs,cfg):
        self.start=time.perf_counter();self.tasks=tasks;self.feasible=feasible
        self.costs=costs;self.cfg=cfg;self.events=[]
        self.best=math.inf;self.bound=-math.inf;self.assignment=None
        # Independent lower bound: relax every shared capacity.
        lower=sum(min(costs[(t.id,*o)]['objective'] for o in feasible[t.id]) for t in tasks)
        self.record(bound=lower,label='independent_task_bound')

    def elapsed(self):return time.perf_counter()-self.start

    def record(self,assignment=None,bound=None,label='progress'):
        changed=False
        if assignment is not None:
            if set(assignment)!={t.id for t in self.tasks}:raise AssertionError('Incomplete incumbent')
            if any(o not in self.feasible[i] for i,o in assignment.items()):raise AssertionError('Illegal option')
            checked=base.evaluate_assignment('check',assignment,self.tasks,self.costs,self.cfg)
            if checked['edge_overflow'] or checked['local_overflow']:raise AssertionError('Infeasible incumbent')
            value=sum(self.costs[(i,*o)]['objective'] for i,o in assignment.items())
            if value<self.best-1e-7:
                self.best=float(value);self.assignment=dict(assignment);changed=True
        if bound is not None and math.isfinite(float(bound)) and float(bound)>self.bound+1e-7:
            self.bound=float(bound);changed=True
        if self.bound>self.best+1e-4:raise AssertionError('Lower bound exceeds feasible cost')
        if changed or not self.events:
            self.events.append({'time_s':self.elapsed(),'cost':self.best if math.isfinite(self.best) else None,
                                'bound':self.bound if math.isfinite(self.bound) else None,'label':label})


def greedy_density(tasks,feasible,costs,cfg,rng=None):
    """Cloud baseline + destination-specific benefit per occupied work, optional randomization."""
    assignment={}
    usage={}
    by_id={t.id:t for t in tasks}
    for t in tasks:
        clouds=[o for o in feasible[t.id] if o[0]=='cloud']
        if not clouds:raise ValueError('Density baseline requires a cloud fallback.')
        assignment[t.id]=min(clouds,key=lambda o:costs[(t.id,*o)]['objective'])
    candidates=[]
    for t in tasks:
        baseline=costs[(t.id,*assignment[t.id])]['objective']
        for o in feasible[t.id]:
            entry=costs[(t.id,*o)]
            saving=baseline-entry['objective']
            if o[0]=='cloud' or saving<=0:continue
            work=float(entry.get('compute_demand',1))*int(entry.get('duration',1))
            score=saving/work
            if rng is not None:score*=rng.uniform(.65,1.35)
            candidates.append((-score,-saving,t.id,o))
    assigned=set()
    for _,_,i,o in sorted(candidates):
        if i in assigned:continue
        entry=costs[(i,*o)];demand=float(entry.get('compute_demand',1))
        occupied=cells(by_id[i],o,entry)
        if all(usage.get(c,0)+demand<=capacity(c,cfg) for c in occupied):
            assignment[i]=o;assigned.add(i)
            for c in occupied:usage[c]=usage.get(c,0)+demand
    return assignment


def initial(trace):
    if all(any(o[0]=='cloud' for o in trace.feasible[t.id]) for t in trace.tasks):
        a=greedy_density(trace.tasks,trace.feasible,trace.costs,trace.cfg)
    else:
        # Exported restricted models put the known feasible baseline first.
        a={t.id:trace.feasible[t.id][0] for t in trace.tasks}
    trace.record(a,label='density_warm_start')
    return a


def solve_highs(tasks,feasible,costs,cfg,limit,seed=1):
    trace=Trace(tasks,feasible,costs,cfg);a=initial(trace)
    m=matrix_model(tasks,feasible,costs,cfg)
    matrix=vstack([m.equality,m.resource],format='csr')
    n=len(m.options);h=highspy.Highs()
    for k,v in {'output_flag':False,'threads':1,'random_seed':seed,'mip_rel_gap':0.,'mip_abs_gap':0.}.items():h.setOptionValue(k,v)
    h.addCols(n,m.objective,np.zeros(n),np.ones(n),0,np.zeros(n+1,dtype=np.int32),
              np.array([],dtype=np.int32),np.array([],dtype=float))
    lower=np.r_[np.ones(len(tasks)),np.full(len(m.capacities),-highspy.kHighsInf)]
    upper=np.r_[np.ones(len(tasks)),m.capacities]
    h.addRows(matrix.shape[0],lower,upper,matrix.nnz,matrix.indptr.astype(np.int32),
              matrix.indices.astype(np.int32),matrix.data)
    h.changeColsIntegrality(n,np.arange(n,dtype=np.int32),np.ones(n,dtype=np.uint8))
    warm=np.array([float(a[i]==(d,s)) for i,d,s in m.options])
    h.setSolution(n,np.arange(n,dtype=np.int32),warm)
    def callback(event):
        data=event.data_out
        values=getattr(data,'mip_solution',None)
        incumbent=None
        if values is not None and len(values)==n:
            x=np.asarray(values)
            # Logging callbacks need not contain a complete incumbent vector.
            if np.max(abs(x-np.rint(x)))<1e-6 and np.max(abs(m.equality@x-1))<1e-6:
                if np.all(m.resource@x<=m.capacities+1e-6):
                    incumbent={i:(d,s) for value,(i,d,s) in zip(x,m.options) if value>.5}
        trace.record(incumbent,getattr(data,'mip_dual_bound',None),'highs_callback')
    h.cbMipImprovingSolution.subscribe(callback)
    h.cbMipLogging.subscribe(callback)
    h.cbMipInterrupt.subscribe(lambda e:trace.record(bound=getattr(e.data_out,'mip_dual_bound',None),label='highs_bound'))
    h.setOptionValue('time_limit',max(.001,limit-trace.elapsed()))
    h.run()
    info=h.getInfo();status=str(h.getModelStatus()).split('.')[-1]
    solution=h.getSolution()
    if solution.value_valid:
        decoded={i:(d,s) for value,(i,d,s) in zip(solution.col_value,m.options) if value>.5}
        trace.record(decoded,bound=info.mip_dual_bound,label='highs_final')
    trace.record(bound=trace.best if status=='kOptimal' else info.mip_dual_bound,label='highs_final_bound')
    return trace,{'status':status,'nodes':int(info.mip_node_count),'runtime_s':trace.elapsed()}


def solve_cp(tasks,feasible,costs,cfg,limit,seed=1):
    trace=Trace(tasks,feasible,costs,cfg);a=initial(trace)
    m=matrix_model(tasks,feasible,costs,cfg);scale=10
    integer_costs=np.rint(m.objective*scale).astype(np.int64)
    if not np.allclose(integer_costs/scale,m.objective,atol=1e-7,rtol=0):
        raise ValueError('CP-SAT cost conversion would lose precision.')
    if not np.allclose(m.resource.data,np.rint(m.resource.data),atol=1e-9,rtol=0):
        raise ValueError('CP-SAT requires integer computational demands.')
    model=cp_model.CpModel();x=[model.new_bool_var(f'x{j}') for j in range(len(m.options))]
    for task in tasks:
        model.add_exactly_one(x[j] for j,o in enumerate(m.options) if o[0]==task.id)
    for i,cap in enumerate(m.capacities):
        start,end=m.resource.indptr[i:i+2]
        model.add(sum(int(v)*x[int(j)] for j,v in zip(m.resource.indices[start:end],m.resource.data[start:end]))<=int(cap))
    model.minimize(sum(int(v)*x[j] for j,v in enumerate(integer_costs)))
    for j,(i,d,s) in enumerate(m.options):model.add_hint(x[j],int(a[i]==(d,s)))
    solver=cp_model.CpSolver();solver.parameters.num_search_workers=1
    solver.parameters.random_seed=seed;solver.parameters.relative_gap_limit=0.
    class Callback(cp_model.CpSolverSolutionCallback):
        def on_solution_callback(self):
            assignment={i:(d,s) for var,(i,d,s) in zip(x,m.options) if self.value(var)}
            trace.record(assignment,self.best_objective_bound/scale,'cp_incumbent')
    solver.best_bound_callback=lambda b:trace.record(bound=float(b)/scale,label='cp_bound')
    solver.parameters.max_time_in_seconds=max(.001,limit-trace.elapsed())
    status=solver.solve(model,Callback())
    name=solver.status_name(status)
    if status in [cp_model.FEASIBLE,cp_model.OPTIMAL]:
        assignment={i:(d,s) for var,(i,d,s) in zip(x,m.options) if solver.value(var)}
        trace.record(assignment,solver.best_objective_bound/scale,'cp_final')
    trace.record(bound=trace.best if status==cp_model.OPTIMAL else solver.best_objective_bound/scale,label='cp_final_bound')
    return trace,{'status':name,'nodes':solver.num_branches,'runtime_s':trace.elapsed()}


def solve_density(tasks,feasible,costs,cfg,limit,seed=1):
    """GRASP-style density construction + feasible one-move/swap local search."""
    trace=Trace(tasks,feasible,costs,cfg);current=initial(trace)
    rng=random.Random(seed);by_id={t.id:t for t in tasks};restarts=0
    m=matrix_model(tasks,feasible,costs,cfg)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        # SciPy forwards the native HiGHS threads option despite its warning.
        lp=linprog(m.objective,A_ub=m.resource,b_ub=m.capacities,A_eq=m.equality,
                   b_eq=np.ones(len(tasks)),bounds=(0,1),method='highs',
                   options={'time_limit':max(.001,min(1.,limit-trace.elapsed())),'threads':1})
    if lp.status==0:trace.record(bound=lp.fun,label='lp_lower_bound')
    while trace.elapsed()<limit and restarts<100:
        current=greedy_density(tasks,feasible,costs,cfg,rng)
        trace.record(current,label='density_restart')
        changed=True
        for sweep in range(3):
            if trace.elapsed()>=limit or not changed:break
            changed=False
            # For one-slot packing this includes profitable evictions and swaps.
            order=list(tasks);rng.shuffle(order)
            for task in order:
                if trace.elapsed()>=limit:break
                old=current[task.id];oldvalue=costs[(task.id,*old)]['objective']
                candidate_opts=sorted(feasible[task.id],key=lambda o:costs[(task.id,*o)]['objective'])
                usage={}
                for i,o in current.items():
                    if i==task.id:continue
                    entry=costs[(i,*o)];demand=float(entry.get('compute_demand',1))
                    for cell in cells(by_id[i],o,entry):usage[cell]=usage.get(cell,0)+demand
                for o in candidate_opts:
                    if costs[(task.id,*o)]['objective']>=oldvalue-1e-7:continue
                    entry=costs[(task.id,*o)];demand=float(entry.get('compute_demand',1))
                    occupied=cells(task,o,entry)
                    if all(usage.get(cell,0)+demand<=capacity(cell,cfg) for cell in occupied):
                        current[task.id]=o;changed=True;trace.record(current,label='feasible_move');break
                    # Evict at most one occupant to its best cloud alternative.
                    blockers=[i for i,other in current.items() if i!=task.id and
                              set(cells(by_id[i],other,costs[(i,*other)]))&set(occupied)]
                    best_swap=None
                    for i in blockers:
                        cloud=min((op for op in feasible[i] if op[0]=='cloud'),key=lambda op:costs[(i,*op)]['objective'])
                        gain=(oldvalue-costs[(task.id,*o)]['objective']-
                              (costs[(i,*cloud)]['objective']-costs[(i,*current[i])]['objective']))
                        if gain<=1e-7:continue
                        freed=set(cells(by_id[i],current[i],costs[(i,*current[i])]))
                        otherd=float(costs[(i,*current[i])].get('compute_demand',1))
                        if all(usage.get(cell,0)-(otherd if cell in freed else 0)+demand<=capacity(cell,cfg)
                               for cell in occupied):
                            if best_swap is None or gain>best_swap[0]:best_swap=(gain,i,cloud)
                    if best_swap is not None:
                        _,i,cloud=best_swap;current[i]=cloud;current[task.id]=o
                        changed=True;trace.record(current,label='profitable_eviction');break
        restarts+=1
    return trace,{'status':'HEURISTIC_BUDGET','restarts':restarts,'runtime_s':trace.elapsed()}


def snapshots(trace,budgets):
    rows=[]
    for budget in budgets:
        before=[r for r in trace.events if r['time_s']<=budget]
        r=before[-1] if before else {'cost':None,'bound':None}
        cost,bound=r['cost'],r['bound']
        rows.append({'budget_s':budget,'cost':cost,'bound':bound,
                     'certified_gap_pct':100*(cost-bound)/max(abs(cost),1e-12)
                     if cost is not None and bound is not None else None,
                     'feasible':cost is not None})
    return rows
