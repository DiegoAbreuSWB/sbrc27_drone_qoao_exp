"""Classical baselines and a checked dense simulator for tiny QAOA instances."""
import time
import numpy as np
from scipy.optimize import minimize,milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from qiskit import QuantumCircuit
from model import bits_table,local_search,all_energies


def simulated_annealing(model,start,seed,iterations=600,restarts=3):
    rng=np.random.default_rng(seed);best=np.array(start).copy();best_cost=model.cost(best)
    evaluations=1
    temp0=max(float(model.weights.sum()/max(model.qubits,1)),.01)
    for r in range(restarts):
        x=np.array(start).copy() if r==0 else rng.integers(0,2,model.qubits)
        value=model.cost(x);evaluations+=1
        for step in range(iterations):
            i=int(rng.integers(model.qubits));candidate=x.copy();candidate[i]^=1
            new=model.cost(candidate);evaluations+=1
            temp=temp0*(.001**(step/max(1,iterations-1)))
            if new<=value or rng.random()<np.exp(min(0,(value-new)/temp)):
                x=candidate;value=new
                if value<best_cost:best=x.copy();best_cost=value
    return best,evaluations


def multistart_local(model,seed,starts=16):
    rng=np.random.default_rng(seed);best=None;cost=float('inf');evaluations=0
    for r in range(starts):
        initial=model.previous if r==0 else rng.integers(0,2,model.qubits)
        x,n=local_search(model,initial);evaluations+=n
        value=model.cost(x)
        if value<cost:best=x;cost=value
    return best,evaluations


def exact_milp(model,time_limit=10.):
    """Continuous cut variables + binary channel variables; no weight rounding."""
    n=model.qubits;pairs=[(i,j) for i in range(n) for j in range(i+1,n)]
    objective=np.r_[model.switching*(1-2*model.previous),[-model.weights[i,j] for i,j in pairs]]
    rr=[];cc=[];vv=[];ub=[]
    for k,(i,j) in enumerate(pairs):
        z=n+k
        # z=|x_i-x_j| for binary x, with continuous 0<=z<=1.
        terms=[({z:1,i:-1,j:-1},0),({z:1,i:1,j:1},2),
               ({i:1,j:-1,z:-1},0),({j:1,i:-1,z:-1},0)]
        for row,b in terms:
            index=len(ub);ub.append(b)
            for col,v in row.items():rr.append(index);cc.append(col);vv.append(v)
    matrix=coo_matrix((vv,(rr,cc)),shape=(len(ub),len(objective))).tocsc()
    started=time.perf_counter()
    result=milp(objective,integrality=np.r_[np.ones(n),np.zeros(len(pairs))],bounds=Bounds(0,1),
        constraints=LinearConstraint(matrix,np.full(len(ub),-np.inf),ub),
        options={'time_limit':time_limit,'mip_rel_gap':0.})
    bits=np.rint(result.x[:n]).astype(int) if result.x is not None else None
    constant=float(np.triu(model.weights,1).sum()+model.switching@model.previous+model.noise_constant)
    return {'status':'OPTIMAL' if result.status==0 else str(result.status),
            'cost':model.cost(bits) if bits is not None else None,'bits':bits,
            'bound':float(result.mip_dual_bound+constant) if getattr(result,'mip_dual_bound',None) is not None else None,
            'runtime_s':time.perf_counter()-started}


def sdp_rounding(model,seed,rounds=256):
    """Nonnegative weighted-cut SDP with opposite fixed channel anchors.

    Numeric SDP objective is a heuristic relaxation diagnostic, NOT a rigorously
    certified bound. Final discrete samples are evaluated in the original model.
    """
    import cvxpy as cp
    # Eliminate the second antipodal anchor analytically. Keeping two anchors
    # with X_ab=-1 puts the SDP on a singular face and needlessly hurts accuracy.
    n=model.qubits;k=n+1;anchor0=n
    x=cp.Variable((k,k),symmetric=True)
    objective=(.25*cp.sum(cp.multiply(model.weights,1-x[:n,:n]))+
               .5*cp.sum(cp.multiply(model.switching,1+cp.multiply(1-2*model.previous,x[:n,anchor0]))))
    problem=cp.Problem(cp.Maximize(objective),[x>>0,cp.diag(x)==1])
    started=time.perf_counter();problem.solve(solver='CLARABEL',verbose=False)
    if x.value is None:raise RuntimeError('SDP baseline failed: '+str(problem.status))
    vals,vecs=np.linalg.eigh((x.value+x.value.T)/2)
    vectors=vecs@np.diag(np.sqrt(np.maximum(vals,0)))
    rng=np.random.default_rng(seed);best=model.previous.copy();bestvalue=model.cost(best)
    for _ in range(rounds):
        signs=(vectors@rng.normal(size=k))>0
        bits=np.logical_xor(signs[:n],signs[anchor0]).astype(int)
        value=model.cost(bits)
        if value<bestvalue:best=bits;bestvalue=value
    return best,{'runtime_s':time.perf_counter()-started,'roundings':rounds,'sdp_status':problem.status}


def circuit(model,gammas,betas,start=None,epsilon=.1,measure=False):
    qc=QuantumCircuit(model.qubits)
    theta=None
    if start is None:qc.h(range(model.qubits))
    else:
        theta=2*np.arcsin(np.sqrt(np.where(np.asarray(start)==1,1-epsilon,epsilon)))
        for i,a in enumerate(theta):qc.ry(float(a),i)
    for gamma,beta in zip(gammas,betas):
        for i,v in enumerate(model.linear):qc.rz(-float(gamma)*float(v)/model.scale,i)
        for (i,j),v in model.quadratic.items():
            qc.rz(-float(gamma)*v/(2*model.scale),i);qc.rz(-float(gamma)*v/(2*model.scale),j)
            qc.rzz(float(gamma)*v/(2*model.scale),i,j)
        if theta is None:qc.rx(2*float(beta),range(model.qubits))
        else:
            for i,a in enumerate(theta):
                qc.ry(-float(a),i);qc.rz(2*float(beta),i);qc.ry(float(a),i)
    if measure:qc.measure_all()
    return qc


def initial_state(n,start=None,epsilon=.1):
    if start is None:return np.full(1<<n,2**(-n/2),dtype=complex)
    bits=bits_table(n);p=np.where(np.asarray(start)==1,1-epsilon,epsilon)
    return np.sqrt(np.prod(np.where(bits,p,1-p),axis=1)).astype(complex)


def state(model,gammas,betas,energies=None,start=None,epsilon=.1):
    energies=all_energies(model) if energies is None else energies
    psi=initial_state(model.qubits,start,epsilon)
    theta=None if start is None else 2*np.arcsin(np.sqrt(np.where(np.asarray(start)==1,1-epsilon,epsilon)))
    for gamma,beta in zip(gammas,betas):
        # Remove the constant phase to improve floating-point stability.
        psi*=np.exp(-1j*gamma*(energies-model.constant)/model.scale)
        c=np.cos(beta);s=-1j*np.sin(beta)
        for q in range(model.qubits):
            view=psi.reshape(-1,2,1<<q);a=view[:,0,:].copy();b=view[:,1,:].copy()
            if theta is None:
                view[:,0,:]=c*a+s*b;view[:,1,:]=s*a+c*b
            else:
                z=np.cos(theta[q]);x=np.sin(theta[q])
                view[:,0,:]=(c+s*z)*a+s*x*b
                view[:,1,:]=s*x*a+(c-s*z)*b
    return psi


def optimize(model,depth,seed,start=None,starts=3,maxiter=100,previous_angles=None):
    energies=all_energies(model);rng=np.random.default_rng(seed);calls=[0]
    def objective(x):
        calls[0]+=1
        p=abs(state(model,x[:depth],x[depth:],energies,start))**2
        return float(p@energies)
    candidates=[np.zeros(2*depth)]
    if previous_angles is not None:
        g,b=previous_angles
        candidates[0]=np.r_[list(g)+[0.],list(b)+[0.]]
    for _ in range(starts-1):candidates.append(np.r_[rng.uniform(0,2*np.pi,depth),rng.uniform(0,np.pi/2,depth)])
    best=np.zeros(2*depth);best_value=objective(best);started=time.perf_counter()
    for x in candidates:
        # Keep every starting point too: a local optimizer must not discard it.
        v=objective(x)
        if v<best_value:best=x.copy();best_value=v
        result=minimize(objective,x,method='COBYLA',options={'maxiter':maxiter,'rhobeg':.4})
        if result.fun<best_value:best=result.x.copy();best_value=float(result.fun)
    return {'gammas':best[:depth].tolist(),'betas':best[depth:].tolist(),
            'expected_cost':best_value,'evaluations':calls[0],'training_s':time.perf_counter()-started}
