"""Finalize this active experiment's artifacts after all four QPU jobs are collected.

No circuits are submitted here. campaign.py watch owns the preregistered jobs.
"""
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
HARDWARE=ROOT.parent/'ibm_quantum/runs/replication_coupled'
OUT=ROOT/'results/extended'


def main():
    paths=[HARDWARE/f'round{r}_{p}'/'results.csv' for r in [1,2] for p in ['basic','suppressed']]
    while not all(p.exists() for p in paths):
        failures=[]
        for path in HARDWARE.glob('round*_*/*status.json'):
            status=json.loads(path.read_text()).get('status')
            if status in ['ERROR','CANCELLED']:failures.append(str(path))
        if failures:
            (OUT/'FINALIZATION_ERROR.json').write_text(json.dumps({'failed_jobs':failures}),encoding='utf-8')
            raise RuntimeError('A hardware job failed; inspect its status before continuing.')
        time.sleep(30)
    # Archive additional execution metadata, then derive reports from raw counts.
    subprocess.run([sys.executable,str(ROOT.parent/'ibm_quantum/campaign.py'),'archive'],check=True)
    subprocess.run([sys.executable,str(ROOT/'analyze_extended.py')],check=True)
    if not (OUT/'manuscript_updated.zip').exists():
        subprocess.run([sys.executable,str(ROOT/'build_manuscript_update.py')],check=True)
    (OUT/'COMPLETED.json').write_text(json.dumps({'completed_utc':datetime.now(timezone.utc).isoformat(),
        'classical_cases':16,'classical_traces':48,'quantum_jobs':4,
        'quantum_shots':172032,'manuscript':'manuscript_updated.zip','latex_pdf_compiled':False},indent=2),encoding='utf-8')
    print('All artifacts finalized:',OUT,flush=True)


if __name__=='__main__':main()
