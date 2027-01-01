"""Physical two-channel UAV link assignment with switching cost.

One active transmitter per drone and one scheduled uplink per receiver are fixed
by a classical scheduler. Both orthogonal channels have identical propagation,
noise and bandwidth. Every bitstring is a legal channel assignment, not a QoS
guarantee. No path loss, frequency selection or interference couplings are learned
from QAOA performance.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import csv
import numpy as np

ROOT=Path(__file__).resolve().parent
# "crossing" is a retained dataset ID for receivers on a ring. These snapshots
# do not encode actual crossing flight paths or validate continuous kinematics.
FAMILIES=['spread','clustered','corridor','crossing']


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x)),encoding='utf-8')
    temporary.replace(path)


def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding='utf-8') as f:return list(csv.DictReader(f))


@dataclass
class ChannelModel:
    weights:np.ndarray
    switching:np.ndarray
    previous:np.ndarray
    noise_constant:float

    @property
    def qubits(self):return len(self.previous)

    @property
    def linear(self):return -self.weights.sum(axis=1)+self.switching*(1-2*self.previous)

    @property
    def quadratic(self):
        return {(i,j):2*float(self.weights[i,j]) for i in range(self.qubits) for j in range(i+1,self.qubits)
                if self.weights[i,j]!=0}

    @property
    def constant(self):return self.noise_constant+float(np.triu(self.weights,1).sum()+self.switching@self.previous)

    @property
    def scale(self):return max(1e-12,float(np.max(np.abs(self.linear))),
                                max((abs(v) for v in self.quadratic.values()),default=0.))

    def cost(self,bits):
        x=np.asarray(bits,dtype=int)
        same=x[:,None]==x[None,:]
        return float(self.noise_constant+np.triu(self.weights*same,1).sum()+self.switching@(x!=self.previous))

    def serialize(self):
        return {'weights':self.weights.tolist(),'switching':self.switching.tolist(),
                'previous':self.previous.tolist(),'noise_constant':self.noise_constant,
                'linear':self.linear.tolist(),'quadratic':[[i,j,v] for (i,j),v in self.quadratic.items()],
                'constant':self.constant,'qubits':self.qubits,'scale':self.scale}

    @classmethod
    def deserialize(cls,data):
        return cls(np.array(data['weights']),np.array(data['switching']),np.array(data['previous'],dtype=int),float(data['noise_constant']))


def bits_table(n):
    if n>20:raise ValueError('Exhaustive evaluation limited to 20 bits.')
    return ((np.arange(1<<n,dtype=np.uint64)[:,None]>>np.arange(n,dtype=np.uint64))&1).astype(np.uint8)


def all_energies(model):
    bits=bits_table(model.qubits)
    values=np.full(len(bits),model.constant)
    values+=bits@model.linear
    for (i,j),v in model.quadratic.items():values+=v*bits[:,i]*bits[:,j]
    return values


def scenario(family,n,seed):
    rng=np.random.default_rng(seed)
    if family=='spread':
        side=int(np.ceil(np.sqrt(n)))
        rx=np.array([(i%side*180.,i//side*180.) for i in range(n)])
        rx+=rng.normal(0,15,rx.shape)
    elif family=='clustered':rx=rng.normal(0,65,(n,2))
    elif family=='corridor':rx=np.c_[np.linspace(-300,300,n),rng.normal(0,12,n)]
    elif family=='crossing':
        angles=np.linspace(0,2*np.pi,n,endpoint=False)
        rx=150*np.c_[np.cos(angles),np.sin(angles)]
    else:raise ValueError(family)
    tx=np.c_[rx+rng.normal(0,45,(n,2)),rng.uniform(60,100,n)]
    velocities=rng.normal(0,2.5,(n,2))
    smooth=tx.copy();smooth[:,:2]+=2.*velocities
    abrupt=smooth.copy();abrupt[:,:2]+=rng.normal(0,65,(n,2))
    priority=np.where(np.arange(n)%3==0,8.,1.)
    power_w=10**((rng.uniform(18,23,n)-30)/10)
    shadow_db=rng.normal(0,2,(n,n))
    return {'family':family,'n':n,'seed':seed,'receiver_xyz':np.c_[rx,np.zeros(n)].tolist(),
            'transmitter_snapshots':[tx.tolist(),smooth.tolist(),abrupt.tolist()],
            'snapshot_names':['initial','smooth','abrupt'],'priority':priority.tolist(),
            'power_w':power_w.tolist(),'shadow_db':shadow_db.tolist(),
            'payload_bits':rng.uniform(3e5,1.2e6,n).tolist(),
            'deadline_s':np.where(priority>1,.06,.15).tolist(),
            'carrier_hz':2.4e9,'bandwidth_hz':1e7,'noise_figure_db':7.,'path_loss_exponent':2.2,
            'switching_coefficient':.02,'processing_delay_s':.005,'switching_delay_s':.001,
            'note':'Synthetic geometry-based channel; fixed shadowing across snapshots; no field calibration. Distinct receivers, one prescheduled link each.'}


def received_powers(data,snapshot):
    tx=np.array(data['transmitter_snapshots'][snapshot]);rx=np.array(data['receiver_xyz'])
    distance=np.maximum(1.,np.linalg.norm(tx[:,None,:]-rx[None,:,:],axis=2))
    gain=(299792458/data['carrier_hz']/(4*np.pi))**2*distance**(-data['path_loss_exponent'])
    gain*=10**(np.array(data['shadow_db'])/10)
    return np.array(data['power_w'])[:,None]*gain  # transmitter j -> receiver i


def build_model(data,snapshot,previous):
    received=received_powers(data,snapshot)
    desired=np.diag(received)
    priority=np.array(data['priority'])
    # priority_i * interference_{j->i}/desired_i
    directed=received*(priority/desired)[None,:]
    np.fill_diagonal(directed,0.)
    w=directed+directed.T
    noise_w=10**((-174+10*np.log10(data['bandwidth_hz'])+data['noise_figure_db']-30)/10)
    return ChannelModel(w,data['switching_coefficient']*priority,np.asarray(previous,dtype=int),
                        float(np.sum(priority*noise_w/desired)))


def physical_metrics(data,snapshot,model,bits):
    x=np.asarray(bits,dtype=int);r=received_powers(data,snapshot);desired=np.diag(r)
    same=x[:,None]==x[None,:]
    interference=(r*same).sum(axis=0)-desired
    noise=10**((-174+10*np.log10(data['bandwidth_hz'])+data['noise_figure_db']-30)/10)
    sinr=desired/(noise+np.maximum(interference,0))
    rate=data['bandwidth_hz']*np.log2(1+sinr)
    switched=x!=model.previous
    delay=np.array(data['payload_bits'])/rate+data['processing_delay_s']+data['switching_delay_s']*switched
    success=delay<=np.array(data['deadline_s']);critical=np.array(data['priority'])>1
    return {'objective':model.cost(x),'weighted_inverse_sinr':float(np.array(data['priority'])@(1/sinr)),
            'sum_rate_mbps':float(rate.sum()/1e6),'deadline_success':float(success.mean()),
            'critical_deadline_success':float(success[critical].mean()),
            'mean_latency_ms':float(delay.mean()*1000),'switches':int(switched.sum()),
            'tx_energy_j':float(np.array(data['power_w'])@(np.array(data['payload_bits'])/rate))}


def local_search(model,initial):
    x=np.array(initial,dtype=int).copy();value=model.cost(x);evaluations=1
    for _ in range(10*model.qubits):
        scores=[]
        for i in range(model.qubits):
            candidate=x.copy();candidate[i]^=1;scores.append(model.cost(candidate));evaluations+=1
        i=int(np.argmin(scores))
        if scores[i]>=value-1e-10:break
        x[i]^=1;value=scores[i]
    return x,evaluations


def local_refinement_map(energies,n):
    indices=np.arange(len(energies));neighbors=indices[:,None]^(1<<np.arange(n))
    best=neighbors[np.arange(len(indices)),np.argmin(energies[neighbors],axis=1)]
    improves=energies[best]<energies-1e-10
    mapping=indices.copy()
    for i in np.argsort(energies):
        if improves[i]:mapping[i]=mapping[best[i]]
    return mapping


def physical_arrays(data,snapshot,model):
    bits=bits_table(model.qubits);r=received_powers(data,snapshot);desired=np.diag(r)
    same=bits[:,:,None]==bits[:,None,:]
    interference=(r[None,:,:]*same).sum(axis=1)-desired
    noise=10**((-174+10*np.log10(data['bandwidth_hz'])+data['noise_figure_db']-30)/10)
    sinr=desired/(noise+np.maximum(interference,0))
    rate=data['bandwidth_hz']*np.log2(1+sinr)
    switched=bits!=model.previous
    delays=np.array(data['payload_bits'])/rate+data['processing_delay_s']+data['switching_delay_s']*switched
    hit=delays<=np.array(data['deadline_s']);critical=np.array(data['priority'])>1
    return {'sum_rate_mbps':rate.sum(axis=1)/1e6,'deadline_success':hit.mean(axis=1),
            'critical_deadline_success':hit[:,critical].mean(axis=1),
            'mean_latency_ms':delays.mean(axis=1)*1000,'switches':switched.sum(axis=1)}
