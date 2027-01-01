"""Numerically stable equivalent anchored-SDP baseline, same predefined cases."""
import time
from model import *
from algorithms import sdp_rounding


def main():
    out=ROOT/'results/main'
    initial=out/'sdp_results_initial.csv'
    if not initial.exists():(out/'sdp_results.csv').rename(initial)
    original=read_csv(initial);rows=[]
    for row in original:
        family=row['family'];n=int(row['links']);seed=int(row['seed']);snapshot=int(row['snapshot'])
        record=load(out/'scenarios'/f'{family}_{n}_{seed}.json')
        model=ChannelModel.deserialize(record['models'][snapshot]);data=record['data']
        bits,info=sdp_rounding(model,seed+snapshot)
        optimum=float(all_energies(model).min())
        identity={k:row[k] for k in ['family','links','seed','seed_offset','snapshot','mobility']}
        rows.append(dict(identity,method='SDP rounding',**physical_metrics(data,snapshot,model,bits),
                         gap_pct=100*(model.cost(bits)-optimum)/max(abs(optimum),1e-12),**info))
    write_csv(out/'sdp_results.csv',rows)
    save(out/'sdp_numerical_revision.json',{'cases':len(rows),'roundings':256,
         'change':'Analytically eliminate the antipodal second anchor to avoid a singular SDP face. Same optimization relaxation and seeded rounding rule; all predefined cases rerun, none selected by performance.',
         'original_preserved':'sdp_results_initial.csv','certified_bound_claimed':False,
         'statuses':{s:sum(r['sdp_status']==s for r in rows) for s in set(r['sdp_status'] for r in rows)}})
    print('Stable SDP baselines:',len(rows))


if __name__=='__main__':main()
