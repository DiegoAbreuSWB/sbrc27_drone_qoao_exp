"""Long continuous trajectories, QoS diagnostics, and scaling without large dense simulators."""
from campaign import *
import copy

def long_trajectory(family,seed):
    data=ch.scenario(family,8,seed);rng=np.random.default_rng(seed+99)
    position=np.array(data['transmitter_snapshots'][0]);velocity=np.zeros((8,2));positions=[];shadows=[];shadow=np.array(data['shadow_db'])
    for t in range(20):
        if t:
            acceleration=rng.normal(0,.2,(8,2));norm=np.linalg.norm(acceleration,axis=1);acceleration*=np.minimum(1,.5/np.maximum(norm,1e-12))[:,None]
            velocity+=2*acceleration;norm=np.linalg.norm(velocity,axis=1);velocity*=np.minimum(1,10/np.maximum(norm,1e-12))[:,None]
            position=position.copy();position[:,:2]+=2*velocity
        if t in [7,14]:shadow=shadow+rng.normal(0,3,shadow.shape)
        positions.append(position.tolist());shadows.append(shadow.tolist())
    data.update(transmitter_snapshots=positions,snapshot_names=[str(i) for i in range(20)],shadow_snapshots=shadows,
                mobility_note='Continuous horizontal motion, <=10 m/s and <=0.5 m/s^2 acceleration; abrupt events change shadowing by sigma 3 dB at t=7/14, not drone positions.')
    return data

def temporal():
    out=OUT/'channel_temporal';out.mkdir(exist_ok=True);(out/'trajectories').mkdir(exist_ok=True)
    save(out/'protocol.json',dict(parent_protocol_sha256=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),
        created_utc=now(),policies=['frozen','periodic5','drift20pct','always'],drift_definition='Relative Frobenius change in pair weights >=0.2 since last training',
        mobility='Bounded continuous XY motion. Shadowing events at windows 7 and 14.',qos='Exact enumeration of service-constrained assignments in each 8-link window; thresholds .95 overall and .95 critical.',
        sample_budget=256,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    rows=[];classic=[];service_rows=[]
    for fi,family in enumerate(ch.FAMILIES):
        for offset in range(5):
            seed=9200000+fi*1000+offset;data=long_trajectory(family,seed);save(out/'trajectories'/f'{family}_{seed}.json',data)
            previous=np.arange(8)%2;last={};training_total={};a_cache={}
            for t in range(20):
                current=dict(data,shadow_db=data['shadow_snapshots'][t]);m=ch.build_model(current,t,previous);e=ch.all_energies(m);ref=ch.local_refinement_map(e,8);physical=ch.physical_arrays(current,t,m)
                good_service=(physical['deadline_success']>=.95-1e-9)&(physical['critical_deadline_success']>=.95-1e-9)
                optidx=int(e.argmin());service_ref=float(e[good_service].min()) if good_service.any() else None
                service_rows.append(dict(family=family,seed=seed,snapshot=t,service_feasible=bool(good_service.any()),service_feasible_states=int(good_service.sum()),proxy_optimum=float(e.min()),service_constrained_optimum=service_ref,
                    proxy_opt_deadline_success=physical['deadline_success'][optidx],proxy_opt_critical_success=physical['critical_deadline_success'][optidx]))
                local,_=ch.local_search(m,previous)
                for name,fn in [('Previous',lambda:(previous,1)),('Previous + local',lambda:(local,1)),('Multistart16',lambda:qa.multistart_local(m,seed+t)),('SA',lambda:qa.simulated_annealing(m,previous,seed+t))]:
                    started=time.perf_counter();x,ev=fn();v=m.cost(x);classic.append(dict(family=family,seed=seed,snapshot=t,method=name,**ch.physical_metrics(current,t,m,x),gap_pct=100*(v-e.min())/abs(e.min()),runtime_s=time.perf_counter()-started,evaluations=ev))
                for ansatz in ['standard','warm']:
                    start=previous if ansatz=='warm' else None
                    # Same target optimizer result may be charged to multiple policies. This avoids optimizer-seed confounding.
                    def train():
                        key=(t,ansatz)
                        if key not in a_cache:a_cache[key]=qa.optimize(m,2,seed+t*10+(ansatz=='warm'),start,starts=2,maxiter=80)
                        return a_cache[key]
                    for policy in ['frozen','periodic5','drift20pct','always','P0']:
                        key=(ansatz,policy);retrain=False;drift=0.
                        if policy!='P0':
                            if key in last:drift=float(np.linalg.norm(m.weights-last[key]['weights'])/max(np.linalg.norm(last[key]['weights']),1e-12))
                            retrain=t==0 or policy=='always' or (policy=='periodic5' and t-last[key]['snapshot']>=5) or (policy=='drift20pct' and drift>=.2)
                            if retrain:
                                a=train();last[key]=dict(angles=a,weights=m.weights.copy(),snapshot=t);training_total[key]=training_total.get(key,0.)+a['training_s']
                            a=last[key]['angles'];p=abs(qa.state(m,a['gammas'],a['betas'],energies=e,start=start))**2
                        else:p=abs(qa.initial_state(8,start))**2
                        identity=dict(family=family,seed=seed,snapshot=t,ansatz=ansatz,policy=policy,retrained=retrain,drift_since_training=drift,
                            training_s_this_window=a['training_s'] if retrain else 0.,training_s_cumulative=training_total.get(key,0.),simulation='ideal exact statevector, frozen offline-trained parameters')
                        for label,rf in [('raw',None),('local',ref)]:
                            br=budget_metrics(e,np.ones(len(e),bool),p,float(e.min()),dict(identity,refinement=label),rf,service=physical)
                            r=next(r for r in br if r['budget']==256 and r['gap_pct']==5.)
                            idx=np.arange(len(e)) if rf is None else rf
                            r.update(expected_cost=float(p@e[idx]),p_optimal=float(p[np.isclose(e[idx],e.min(),atol=1e-7,rtol=0)].sum()),
                                     expected_deadline_success=float(p@physical['deadline_success'][idx]),expected_critical_success=float(p@physical['critical_deadline_success'][idx]))
                            if service_ref is not None:
                                q=good_service[idx]&(e[idx]<=service_ref*1.05+1e-7);r['p_batch_within_5pct_service_optimum']=1-(1-float(p[q].sum()))**256
                            else:r['p_batch_within_5pct_service_optimum']=None
                            rows.append(r)
                previous=local.copy()
            write_csv(out/'quantum_results.csv',rows);write_csv(out/'classical_results.csv',classic);write_csv(out/'service_feasibility.csv',service_rows)
            print('Temporal',family,offset+1,flush=True)
    save(out/'COMPLETE.json',dict(trajectories=20,snapshots=400,quantum_rows=len(rows),classical_rows=len(classic),completed_utc=now()))

def sparse_model(m,retain):
    pairs=sorted([(v,i,j) for (i,j),v in m.quadratic.items()]);w=m.weights.copy();total=float(np.triu(w,1).sum());removed=0.
    for v,i,j in pairs:
        if removed+v/2>(1-retain)*total+1e-12:break
        w[i,j]=w[j,i]=0;removed+=v/2
    return ch.ChannelModel(w,m.switching.copy(),m.previous.copy(),m.noise_constant),removed

def scale():
    out=OUT/'channel_scale';out.mkdir(exist_ok=True);(out/'models').mkdir(exist_ok=True);rows=[];sp=[];quantum=[]
    save(out/'protocol.json',dict(created_utc=now(),sizes=PROTOCOL['classical_channel_sizes'],families=ch.FAMILIES,seeds_each=3,
       milp_time_limit_s=3.,dense_quantum_max_qubits=16,ideal_selection='First seed per geometry at 8/12/16 links, p=2, both ansatzes.',
       larger_quantum='8-qubit block hybrid only; never reported as a full 24/32/48/64-qubit quantum simulation.',
       sparsification='Delete smallest nonnegative pair penalties up to omitted weight budget. Evaluate every returned solution in ORIGINAL full objective.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for n in PROTOCOL['classical_channel_sizes']:
        for fi,family in enumerate(ch.FAMILIES):
            for offset in range(3):
                seed=9300000+fi*10000+n*100+offset;data=ch.scenario(family,n,seed);previous=np.arange(n)%2;m=ch.build_model(data,1,previous)
                answer=qa.exact_milp(m,3.);reference=answer['cost'] if answer['status']=='OPTIMAL' else None
                candidates={};times={}
                for name,fn in [('Local',lambda:ch.local_search(m,previous)),('Multistart16',lambda:qa.multistart_local(m,seed)),('SA',lambda:qa.simulated_annealing(m,previous,seed))]:
                    t=time.perf_counter();candidates[name]=fn()[0];times[name]=time.perf_counter()-t
                if answer['bits'] is not None:candidates['MILP']=answer['bits'];times['MILP']=answer['runtime_s']
                for name,x in candidates.items():
                    val=m.cost(x);rows.append(dict(links=n,family=family,seed=seed,method=name,**ch.physical_metrics(data,1,m,x),runtime_s=times[name],reference_status=answer['status'],reference_cost=reference,lower_bound=answer['bound'],gap_to_optimum_pct=100*(val-reference)/abs(reference) if reference is not None else None,certified_gap_upper_pct=100*(val-answer['bound'])/max(abs(val),1e-12) if answer['bound'] is not None else None))
                save(out/'models'/f'{family}_{n}_{seed}.json',dict(model=m.serialize(),data=data,reference=answer))
                for retained in PROTOCOL['sparsification_retained_weight']:
                    sm,omitted=sparse_model(m,retained);x,ev=qa.multistart_local(sm,seed);v=m.cost(x)
                    sp.append(dict(links=n,family=family,seed=seed,retained_weight=retained,omitted_weight=omitted,interaction_edges=len(sm.quadratic),original_edges=len(m.quadratic),sparse_cost=sm.cost(x),original_cost=v,
                        original_optimum=reference,gap_original_pct=100*(v-reference)/abs(reference) if reference is not None else None,
                        error_bound_verified=-1e-8<=v-sm.cost(x)<=omitted+1e-7,note='Omitted-weight bound applies to objective perturbation, not to heuristic suboptimality.'))
                    assert sp[-1]['error_bound_verified']
                if n<=16 and offset==0:
                    e=ch.all_energies(m);ref=ch.local_refinement_map(e,n)
                    for ansatz in ['standard','warm']:
                        start=previous if ansatz=='warm' else None;a=qa.optimize(m,2,seed,start,starts=2,maxiter=80)
                        for retain in PROTOCOL['sparsification_retained_weight']:
                            sm,omitted=sparse_model(m,retain);p=abs(qa.state(sm,a['gammas'],a['betas'],start=start))**2
                            for label,rf in [('raw',None),('local',ref)]:
                                quantum+= [r for r in budget_metrics(e,np.ones(len(e),bool),p,float(e.min()),dict(links=n,family=family,seed=seed,ansatz=ansatz,retained_weight=retain,refinement=label,training_s=a['training_s']),rf) if r['gap_pct']==5 and r['budget']==256]
                if n>=24:
                    payload={'linear':m.linear.tolist(),'quadratic':[[i,j,v] for (i,j),v in m.quadratic.items()],'constant':m.constant}
                    for method in ['Block Uniform + local','Block Warm P0 + local','Block QAOA warm + local','Block Exact']:
                        x=previous.copy();t0=time.perf_counter();training_s=0.;blocks=np.random.default_rng(seed).permutation(n)
                        for block in np.array_split(blocks,int(np.ceil(n/8))):
                            active=sorted(block.tolist());bm=restrict(payload,x,active);be=ch.all_energies(bm);bits=ch.bits_table(len(active));rf=ch.local_refinement_map(be,len(active))
                            if method=='Block Exact':winner=int(be.argmin())
                            else:
                                start=bm.previous if 'Warm' in method or 'QAOA' in method else None
                                if 'QAOA' in method:
                                    a=qa.optimize(bm,2,seed+int(block[0]),start,starts=2,maxiter=80);training_s+=a['training_s'];p=abs(qa.state(bm,a['gammas'],a['betas'],start=start))**2
                                else:p=abs(qa.initial_state(bm.qubits,start))**2
                                draws=np.random.default_rng(seed+int(block[0])).choice(len(be),256,p=p/p.sum());draws=rf[draws];winner=int(draws[np.argmin(be[draws])])
                            x[active]=bits[winner]
                        value=m.cost(x);rows.append(dict(links=n,family=family,seed=seed,method=method,**ch.physical_metrics(data,1,m,x),runtime_s=time.perf_counter()-t0,training_s=training_s,reference_status=answer['status'],reference_cost=reference,lower_bound=answer['bound'],gap_to_optimum_pct=100*(value-reference)/abs(reference) if reference is not None else None,certified_gap_upper_pct=100*(value-answer['bound'])/max(abs(value),1e-12) if answer['bound'] is not None else None,quantum_block_max_qubits=8))
                write_csv(out/'classical_and_block_results.csv',rows);write_csv(out/'sparsification.csv',sp);write_csv(out/'ideal_quantum.csv',quantum)
            print('Scale',n,family,flush=True)
    save(out/'COMPLETE.json',dict(instances=84,rows=len(rows),quantum_rows=len(quantum),completed_utc=now()))

def resources():
    from backend_utils import restricted_target
    from qiskit_ibm_runtime.fake_provider import FakeFez
    from qiskit.transpiler import generate_preset_pass_manager
    out=OUT/'resources';out.mkdir(exist_ok=True);fake=FakeFez();rows=[]
    for n in PROTOCOL['classical_channel_sizes']:
        m=ch.build_model(ch.scenario('spread',n,9400000+n),1,np.arange(n)%2)
        for p in [1,2]:
            qc=qa.circuit(m,[.7]*p,[.3]*p,measure=True);target=restricted_target(fake,n);t=time.perf_counter()
            isa=generate_preset_pass_manager(target=target,optimization_level=1,initial_layout=list(range(n)),seed_transpiler=9400000).run(qc)
            rows.append(dict(links=n,depth_p=p,logical_pair_interactions=len(m.quadratic)*p,compiled_depth=isa.depth(),two_qubit_gates=sum(len(i.qubits)==2 and not getattr(i.operation,'_directive',False) for i in isa.data),compilation_s=time.perf_counter()-t,optimization_level=1,backend='FakeFez snapshot',physical_prefix=list(range(n)),meaning='Resource compilation only, not quality or a hardware execution'))
            write_csv(out/'compiled_resources.csv',rows);print('Resources',n,p,flush=True)
    save(out/'COMPLETE.json',dict(rows=len(rows),completed_utc=now()))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['temporal','scale','resources']);args=parser.parse_args();freeze();globals()[args.command]()
