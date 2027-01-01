"""Audit stored outputs and package the reproducible study without credentials."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from datetime import datetime,timezone
import hashlib
import numpy as np
import pandas as pd
from model import *


def main():
    out=ROOT/'results/main'
    c=pd.read_csv(out/'classical_results.csv');q=pd.read_csv(out/'quantum_ideal.csv')
    v=pd.read_csv(out/'exact_validation.csv');frozen=load(out/'frozen_circuits.json')
    assert len(c)==9000 and len(q)==880 and len(v)==108 and len(frozen)==648
    assert set(v.status)=={'OPTIMAL'}
    assert np.max(abs(v.enumeration-v.milp))<1e-6
    assert np.isfinite(c.objective).all() and (c.gap_pct>=-1e-7).all()
    assert q.normalized_gap.between(-1e-7,1+1e-7).all()
    assert q.p_optimal.between(0,1+1e-8).all()
    assert (q.expected_refined_cost<=q.expected_cost+1e-7).all()
    executions=0;skips=0
    for folder in ['noise','noise_controls']:
        rows=read_csv(out/folder/'results.csv')
        executions+=sum(r['status']=='EXECUTED' for r in rows)
        skips+=sum(r['status']!='EXECUTED' for r in rows)
        counts=list((out/folder).glob('counts_*.json'))
        assert len(counts)==sum(r['status']=='EXECUTED' for r in rows)
        assert all(sum(load(p).values())==2048 for p in counts)
    assert executions==288 and skips==32
    for name,n in [('ibm_ready',6),('ibm_pilot4',4)]:
        folder=ROOT/'results'/name;m=load(folder/'manifest.json')
        assert hashlib.sha256((folder/'plan.json').read_bytes()).hexdigest()==m['plan_sha256']
        assert all(r['links']==n for r in load(folder/'plan.json'))
    save(out/'audit.json',{'checked_utc':datetime.now(timezone.utc).isoformat(),'tests':8,
        'classical_rows':9000,'quantum_ideal_rows':880,'exact_cross_checks':108,
        'frozen_circuits':648,'noise_runs':288,'noise_skips':32,'noise_shots':288*2048,
        'new_hardware_jobs_submitted':False,'plans_hash_checked':True})
    archive=ROOT.parent/'uav_channel_reconfiguration_study.zip'
    files=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts
           and p.suffix not in ['.pyc','.zip'] and not any(word in p.name.lower() for word in ['apikey','.env'])]
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for path in files:z.write(path,str(path.relative_to(ROOT.parent)))
    with ZipFile(archive) as z:assert z.testzip() is None
    print('Audit passed; study package:',archive)


if __name__=='__main__':main()
