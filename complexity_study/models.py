"""Independent sparse exact baselines and genuinely resource-coupled binary models."""
from __future__ import annotations
import sys
import time
import math
import itertools
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix, vstack

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'ibm_quantum'/'article_model'))
import run_article_extended_experiments as base


def cells(task, option, entry):
    destination, start = option
    if destination == 'cloud':
        return []
    resource = ('local', task.drone_id) if destination == 'local' else ('edge', int(destination.split('_')[1]))
    return [(*resource, t) for t in range(start, start + int(entry.get('duration', 1)))]


def capacity(cell, cfg):
    return float(cfg.get('local_capacity', 1) if cell[0] == 'local' else cfg['edge_capacity'])


@dataclass
class AssignmentModel:
    options: list
    objective: np.ndarray
    equality: object
    resource: object
    resource_cells: list
    capacities: np.ndarray
    tasks: list
    costs: dict
    config: dict


def matrix_model(tasks, feasible, costs, cfg):
    options = [(t.id, d, s) for t in tasks for d, s in feasible[t.id]]
    by_id = {t.id: t for t in tasks}
    task_index = {t.id:i for i,t in enumerate(tasks)}
    rr, cc, vv, eqr = [], [], [], []
    cell_index = {}
    for j, (tid, d, s) in enumerate(options):
        eqr.append(task_index[tid])
        entry = costs[(tid,d,s)]
        demand = float(entry.get('compute_demand',1))
        if demand <= 0 or int(entry.get('duration',1)) < 1:
            raise ValueError('Positive demands/durations required.')
        for cell in cells(by_id[tid], (d,s), entry):
            i = cell_index.setdefault(cell,len(cell_index))
            rr.append(i); cc.append(j); vv.append(demand)
    n = len(options)
    eq = coo_matrix((np.ones(n),(eqr,range(n))),shape=(len(tasks),n)).tocsr()
    resource = coo_matrix((vv,(rr,cc)),shape=(len(cell_index),n)).tocsr()
    caps = np.array([capacity(c,cfg) for c in cell_index])
    objective = np.array([costs[o]['objective'] for o in options],dtype=float)
    return AssignmentModel(options,objective,eq,resource,list(cell_index),caps,tasks,costs,cfg)


def solve_exact(tasks, feasible, costs, cfg, method='milp', timeout=10., gap=0.):
    """Flow is an integral bipartite network LP, NEVER a rounded general LP."""
    start = time.perf_counter()
    if method == 'flow':
        if any(float(v.get('compute_demand',1)) != 1 or int(v.get('duration',1)) != 1 for v in costs.values()):
            raise ValueError('Flow baseline requires unit demand and unit duration.')
        if any(float(cfg.get(k,1)) != int(cfg.get(k,1)) for k in ['local_capacity','edge_capacity']):
            raise ValueError('Flow baseline requires integral capacities.')
    model = matrix_model(tasks,feasible,costs,cfg)
    build_time = time.perf_counter()-start
    if method == 'flow':
        result = linprog(model.objective, A_ub=model.resource,b_ub=model.capacities,
            A_eq=model.equality,b_eq=np.ones(len(tasks)),bounds=(0,1),method='highs-ds',
            options={'time_limit':timeout})
    elif method == 'milp':
        matrix = vstack([model.equality,model.resource],format='csc')
        result = milp(model.objective,integrality=np.ones(len(model.options)),bounds=Bounds(0,1),
            constraints=LinearConstraint(matrix,np.r_[np.ones(len(tasks)),np.full(len(model.capacities),-np.inf)],
                                        np.r_[np.ones(len(tasks)),model.capacities]),
            options={'time_limit':timeout,'mip_rel_gap':gap})
    else:
        raise ValueError(method)
    elapsed = time.perf_counter()-start
    assignment = None
    objective = None
    integrality_error = None
    if result.x is not None:
        integrality_error = float(np.max(np.abs(result.x-np.rint(result.x))))
        if method == 'flow' and integrality_error > 1e-6:
            raise AssertionError('Network LP unexpectedly fractional; refusing to round.')
        if integrality_error < 1e-6:
            assignment = {tid:(d,s) for value,(tid,d,s) in zip(result.x,model.options) if value>.5}
            evaluated = base.evaluate_assignment(method,assignment,tasks,costs,cfg)
            if len(assignment) != len(tasks) or evaluated['edge_overflow'] or evaluated['local_overflow']:
                raise AssertionError('Solver returned an invalid assignment.')
            objective = float(sum(costs[(tid,*option)]['objective'] for tid,option in assignment.items()))
    statuses={0:'OPTIMAL',1:'LIMIT',2:'INFEASIBLE',3:'UNBOUNDED',4:'ERROR'}
    optimal = result.status == 0 and (method=='flow' or float(getattr(result,'mip_gap',0.)) <= 1e-9)
    status = statuses.get(result.status,'ERROR')
    if result.status==0 and not optimal:
        status='TARGET_GAP'
    return {'status':status,'cost':objective,'assignment':assignment,
            'runtime_s':elapsed,'build_s':build_time,'solve_s':elapsed-build_time,
            'bound':objective if optimal else getattr(result,'mip_dual_bound',None),
            'gap':getattr(result,'mip_gap',0. if optimal else None),
            'nodes':getattr(result,'mip_node_count',None),'integrality_error':integrality_error,
            'variables':len(model.options),'resource_rows':len(model.capacities),
            'nonzeros':model.equality.nnz+model.resource.nnz,'message':result.message}


def generate(n, family, contention, seed):
    """Controlled synthetic model; fixed horizon/resources, varying capacity pressure."""
    rng = np.random.default_rng(seed)
    cap = {'low':8,'medium':4,'high':2}[contention]
    cfg = {'name':f'{family}_{contention}_{n}', 'tasks':n,'slots':8,'edge_count':2,
           'edge_capacity':cap,'local_capacity':cap,'pressure':'high',
           'iterations':250,'restarts':2,'capacity_penalty_scale':8.}
    tasks=[]; feasible={}; costs={}
    for tid in range(n):
        critical = tid % 3 == 0
        release = int(rng.integers(0,3))
        deadline = min(8, release+int(rng.integers(2,5)))
        task = base.Task(tid,f't{tid}',tid%max(2,math.ceil(n/8)),release,deadline,
                         9. if critical else 1.,'critical' if critical else 'normal',
                         min(7,release+1),tid%2)
        tasks.append(task)
        demand = int(rng.choice([1,1,2])) if family in ['demand','joint'] else 1
        durations = {d:(int(rng.integers(1,4)) if family in ['duration','joint'] else 1)
                     for d in base.destinations(2)}
        feasible[tid]=[]
        for d in base.destinations(2):
            for s in range(release,8):
                duration = durations[d]
                if s+duration>8:
                    continue
                entry=base.assignment_cost(task,d,s,'high',duration)
                entry['compute_demand']=demand
                # Heterogeneous work changes both execution cost and occupied capacity.
                entry['objective']*=demand
                feasible[tid].append((d,s)); costs[(tid,d,s)]=entry
    return tasks,feasible,costs,cfg


def pressure_metrics(tasks,feasible,costs,cfg):
    m=matrix_model(tasks,feasible,costs,cfg)
    pref=np.zeros(len(m.options))
    for t in tasks:
        candidates=[(i,o) for i,o in enumerate(m.options) if o[0]==t.id and o[1].startswith('edge_')]
        if candidates:
            i,_=min(candidates,key=lambda io:m.objective[io[0]])
            pref[i]=1
    load=np.asarray(m.resource@pref).ravel()
    edge=np.array([c[0]=='edge' for c in m.resource_cells])
    ratio=load[edge]/m.capacities[edge]
    return {'preferred_edge_peak_load_ratio':float(ratio.max()) if len(ratio) else 0.,
            'preferred_edge_overloaded_cells':int(np.sum(ratio>1)),
            'preferred_edge_total_work':float(load[edge].sum()),
            'edge_capacity_over_horizon':cfg['edge_count']*cfg['slots']*cfg['edge_capacity']}


def components(n, edges):
    adjacent=[set() for _ in range(n)]
    for i,j in edges:
        adjacent[i].add(j);adjacent[j].add(i)
    sizes=[];seen=set()
    for start in range(n):
        if start in seen:continue
        stack=[start];seen.add(start);size=0
        while stack:
            i=stack.pop();size+=1
            for j in adjacent[i]-seen:
                seen.add(j);stack.append(j)
        sizes.append(size)
    return sorted(sizes,reverse=True)


def coupled_instance(n,seed,version=2):
    """Two real destination/start alternatives per task, all capacity effects retained.

    Unit demand and capacity one allow exact pairwise penalties even for multi-slot
    durations. Unlike independent conflict pairs, variables interact through resource
    cells across tasks. This is a restricted neighbourhood, not the full offloading model.
    """
    tasks,feasible,costs,cfg=generate(n,'duration','high',seed)
    cfg.update(local_capacity=1,edge_capacity=1)
    baseline,_=base.greedy_arrival(tasks,feasible,costs,cfg)
    rng=np.random.default_rng(seed)
    options=[]
    if version not in [1,2]:
        raise ValueError('Unknown coupled model version.')
    occupied={t.id:set(cells(t,baseline[t.id],costs[(t.id,*baseline[t.id])])) for t in tasks}
    for task in tasks:
        alternatives=[o for o in feasible[task.id] if o!=baseline[task.id]]
        contested=[o for o in alternatives if any(set(cells(task,o,costs[(task.id,*o)]))&c
                    for tid,c in occupied.items() if tid!=task.id)]
        pool=sorted(contested or alternatives,key=lambda o:costs[(task.id,*o)]['objective'])[:3]
        # Include freeing moves, rather than requiring every move to hit an
        # occupied cell (which can leave only the planted baseline feasible).
        # A sampled blocker may vacate its cell to cloud, enabling another task.
        if version==2 and baseline[task.id][0]!='cloud' and rng.random()<.55:
            pool=sorted([o for o in alternatives if o[0]=='cloud'],
                        key=lambda o:costs[(task.id,*o)]['objective'])[:1]
            if not pool:
                pool=sorted(alternatives,key=lambda o:costs[(task.id,*o)]['objective'])[:1]
        options.append([baseline[task.id],pool[int(rng.integers(len(pool)))]])
    c0=np.array([costs[(t.id,*o[0])]['objective'] for t,o in zip(tasks,options)])
    delta=np.array([costs[(t.id,*o[1])]['objective']-c for t,o,c in zip(tasks,options,c0)])
    penalty=float(np.sum(np.abs(delta))+1.)
    m={};linear=delta.copy();quadratic={};constant=float(c0.sum())
    for task,opts in zip(tasks,options):
        sets=[set(cells(task,o,costs[(task.id,*o)])) for o in opts]
        for cell in sorted(sets[0]|sets[1]):
            b=int(cell in sets[0]);d=int(cell in sets[1])-b
            m.setdefault(cell,[]).append((task.id,b,d))
    for occupants in m.values():
        for (i,bi,di),(j,bj,dj) in itertools.combinations(occupants,2):
            constant+=penalty*bi*bj
            linear[i]+=penalty*di*bj;linear[j]+=penalty*dj*bi
            key=(min(i,j),max(i,j))
            quadratic[key]=quadratic.get(key,0.)+penalty*di*dj
    quadratic={key:float(v) for key,v in quadratic.items() if abs(v)>1e-9}
    graph=components(n,quadratic)
    payload={'name':f'coupled_{n}_{seed}','model_version':version,'qubits':n,'seed':seed,'constant':constant,
             'linear':linear.tolist(),'quadratic':[[i,j,v] for (i,j),v in sorted(quadratic.items())],
             'penalty':penalty,'options':options,'config':cfg,
             'component_sizes':graph,'largest_component':graph[0],
             'interaction_edges':len(quadratic),
             'selection':'all variables; seeded top-3 contested alternatives plus probabilistic cloud freeing moves in v2; no QAOA selection',
             'meaning':'bit i selects option 0/1 for task i; exact capacity-one restricted neighbourhood'}
    return payload,(tasks,feasible,costs,cfg)


def binary_cost(payload,bits):
    return float(payload['constant']+np.dot(payload['linear'],bits)+
                 sum(v*bits[i]*bits[j] for i,j,v in payload['quadratic']))


def binary_assignment(payload,bits):
    return {i:tuple(opts[int(bits[i])]) for i,opts in enumerate(payload['options'])}


def solve_binary(payload, context, timeout=10.):
    tasks,_,costs,cfg=context
    restricted={i:[tuple(o) for o in opts] for i,opts in enumerate(payload['options'])}
    result=solve_exact(tasks,restricted,costs,cfg,'milp',timeout)
    if result['assignment'] is not None:
        bits=[int(result['assignment'][i]==tuple(opts[1])) for i,opts in enumerate(payload['options'])]
        if not np.isclose(binary_cost(payload,bits),result['cost'],atol=1e-6):
            raise AssertionError('Restricted MILP and QUBO optimum disagree.')
        result['bits']=bits
    return result


def exhaustive_binary(payload):
    n=payload['qubits']
    if n>20:raise ValueError('Exhaustive check limited to 20 variables.')
    indices=np.arange(1<<n,dtype=np.uint64)
    values=np.full(1<<n,payload['constant'],dtype=float)
    bitarrays=[((indices>>i)&1).astype(float) for i in range(n)]
    for i,v in enumerate(payload['linear']):values+=v*bitarrays[i]
    for i,j,v in payload['quadratic']:values+=v*bitarrays[i]*bitarrays[j]
    winner=int(values.argmin())
    return float(values[winner]),[(winner>>i)&1 for i in range(n)]
