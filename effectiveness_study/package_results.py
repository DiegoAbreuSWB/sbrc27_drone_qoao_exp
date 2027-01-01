"""Audit completed local batteries and package results without credentials."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, zipfile

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

expected = {'channel_scale': ('instances',84), 'channel_temporal':('snapshots',400),
 'offloading_integration':('cases',20), 'hardware/local_noise':('simulated_shots',163840),
 'pruning_noise':('simulated_shots',61440), 'strong_classical':('cp_instances',84),
 'warm_extension':('instances',48), 'resources':('rows',14)}
checks = {}
for folder, (key,value) in expected.items():
    actual=load(ROOT/'results'/folder/'COMPLETE.json')
    assert actual[key] == value, folder
    checks[folder]=actual
h=ROOT/'results/hardware'
manifest=load(h/'manifest.json'); plan=load(h/'plan.json')
assert digest(h/'plan.json')==manifest['plan_sha256']
assert len(plan)==120
assert min(r['statevector_fidelity'] for r in plan)>=1-1e-9
assert sorted(load(h/'round1/order.json'))==list(range(120))
assert load(h/'round1/job.json')['circuits']==120
cfg=load(h/'config.json')
assert not any(k.lower() in ['token','apikey','api_key','apikeyvalue'] and v for k,v in cfg.items())

files=[p for p in ROOT.rglob('*') if p.is_file()
       and not any(part in ['__pycache__','tmp','output'] for part in p.relative_to(ROOT).parts)
       and p.suffix not in ['.pyc','.zip'] and p.name != 'audit.json']
files += list((ROOT/'output').glob('*.pdf'))
dependencies=['uav_channel_reconfiguration/model.py','uav_channel_reconfiguration/algorithms.py',
 'complexity_study/models.py','complexity_study/simulate_coupled.py','complexity_study/run_study.py',
 'ibm_quantum/run_ibm.py','ibm_quantum/article_model/run_article_extended_experiments.py',
 'ibm_quantum/article_model/compact_conflict_qubo.py']
files += [PROJECT/p for p in dependencies]
assert all(p.exists() for p in files)
assert not any(p.name.lower()=='apikey.json' for p in files)
audit={'created_utc':datetime.now(timezone.utc).isoformat(), 'local_batteries':checks,
 'hardware_plan_sha256':digest(h/'plan.json'),
 'minimum_independent_statevector_fidelity':min(r['statevector_fidelity'] for r in plan),
 'physical_round1_job':load(h/'round1/job.json'),
 'physical_round1_last_status':load(h/'round1/status.json'),
 'physical_shots_collected':sum(load(p)['physical_shots'] for p in h.glob('round*/COMPLETE.json')),
 'credential_policy':'External key file referenced only; credential contents excluded.',
 'reproduction_note':'Original retrospective input counts remain in the main project; all derived outputs included.',
 'files_sha256':{str(p.relative_to(PROJECT)).replace('\\','/'):digest(p) for p in sorted(files)}}
auditfile=ROOT/'audit.json';auditfile.write_text(json.dumps(audit,indent=2),encoding='utf-8')
out=ROOT/'output/Campanha_Efetividade_UAV_Dados_e_Codigos.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(set(files+[auditfile])):z.write(p,p.relative_to(PROJECT))
print(json.dumps({'archive':str(out),'files':len(set(files+[auditfile])),
 'bytes':out.stat().st_size,'local_audit':'PASS','physical_shots_collected':audit['physical_shots_collected']}))
