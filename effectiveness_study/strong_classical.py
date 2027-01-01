"""Independent CP-SAT reference with explicit integer-rounding error bounds."""
from campaign import *
from ortools.sat.python import cp_model
def run():
    folder=OUT/'strong_classical';folder.mkdir(exist_ok=True)
    save(folder/'protocol.json',dict(created_utc=now(),selection='All 84 new channel scale instances for CP-SAT; first seed per geometry at 32/48/64 for SDP.',
       cp_time_limit_s=3.,workers=1,coefficient_scale=1000000,
       cp_rounding_bound='Sum of absolute coefficient rounding errors. Original optimum lower bound = noise + CP bound / scale - rounding_error. Exact CP status is not labeled exact for original real-valued model.',
       sdp='Numerical SDP objective is not certified. Only rounded assignments are used as primal candidates.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    rows=[];sdp=[];scale=1000000
    for file in sorted((OUT/'channel_scale/models').glob('*.json')):
        item=load(file);m=ch.ChannelModel.deserialize(item['model']);n=m.qubits;seed=item['data']['seed'];started=time.perf_counter()
        model=cp_model.CpModel();x=[model.new_bool_var(f'x{i}') for i in range(n)];terms=[];error=0.
        for i in range(n):
            for j in range(i+1,n):
                w=float(m.weights[i,j]);coef=int(round(w*scale));error+=abs(w-coef/scale)
                same=model.new_bool_var(f's{i}_{j}');model.add(x[i]==x[j]).only_enforce_if(same);model.add(x[i]!=x[j]).only_enforce_if(same.Not());terms.append(coef*same)
        for i in range(n):
            w=float(m.switching[i]);coef=int(round(w*scale));error+=abs(w-coef/scale);terms.append(coef*(x[i] if m.previous[i]==0 else 1-x[i]))
        model.minimize(sum(terms));solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=3.;solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
        status=solver.solve(model);bits=np.array([solver.value(v) for v in x]) if status in [cp_model.OPTIMAL,cp_model.FEASIBLE] else None
        bound=float(m.noise_constant+solver.best_objective_bound/scale-error);cost=m.cost(bits) if bits is not None else None
        if item['reference']['status']=='OPTIMAL':assert bound<=item['reference']['cost']+1e-6
        rows.append(dict(id=file.stem,links=n,family=item['data']['family'],seed=seed,status=solver.status_name(status),original_cost=cost,certified_original_lower_bound=bound,coefficient_rounding_error_bound=error,runtime_s=time.perf_counter()-started,
            certified_gap_upper_pct=100*(cost-bound)/max(abs(cost),1e-12) if cost is not None else None,note='Integer surrogate with rigorous coefficient-error allowance; no original exact-optimum claim.'))
        if n in [32,48,64] and seed%100==0:
            x,meta=qa.sdp_rounding(m,seed,rounds=256);sdp.append(dict(id=file.stem,links=n,family=item['data']['family'],seed=seed,original_cost=m.cost(x),**meta))
        write_csv(folder/'cp_sat.csv',rows);write_csv(folder/'sdp.csv',sdp);print('Strong classical',file.stem,flush=True)
    save(folder/'COMPLETE.json',dict(cp_instances=len(rows),sdp_instances=len(sdp),completed_utc=now()))
if __name__=='__main__':run()
