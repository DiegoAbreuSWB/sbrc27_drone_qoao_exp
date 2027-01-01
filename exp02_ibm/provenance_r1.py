"""R1 provenance: calibration archived at SUBMISSION (snapshot S5) vs calibration in force at EXECUTION
(recovered with IBMBackend.properties(datetime=running), exp02_ibm/historical/). Zero QPU.

Usage: python exp02_ibm/provenance_r1.py
Output: exp02_ibm/historical/r1_submission_vs_execution.json and .csv (per executed circuit)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('RAYON_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'nisq_analysis'))
import c3_select as C3  # noqa: E402
import common as CM  # noqa: E402
import maps as MP  # noqa: E402

R1_JOB = 'dbof02lt7fqc7387p6ag'


def main():
    sub = CM.load_snapshot('S5')
    exe = CM.Calibration(json.loads((HERE / 'historical' / f'ibm_fez_properties_at_execution_{R1_JOB}.json').read_text()))
    out = dict(submission_snapshot_last_update=sub.date, execution_calibration_last_update=exe.date)
    inop = {}
    for lab, cal in (('submission', sub), ('execution', exe)):
        s = MP.inoperable_sets(cal)
        inop[lab] = dict(qubits=sorted(int(q) for q in s['qubits']), cz=sorted(map(list, s['cz'])),
                         rzz=sorted(map(list, s['rzz'])))
    out['inoperable'] = inop
    prefix = list(range(8))
    out['prefix_q0_q7'] = {lab: dict(mean_readout=float(np.mean([cal.readout[q] for q in prefix])),
                                     device_median_readout=float(np.nanmedian(cal.readout)),
                                     mean_cz_prefix=float(np.mean([v for (a, b), v in cal.cz.items()
                                                                   if a in prefix and b in prefix and v < 0.5])),
                                     device_median_cz=float(np.nanmedian([v for v in cal.cz.values() if v < 0.5])))
                           for lab, cal in (('submission', sub), ('execution', exe))}
    k_sub = C3.day_state(sub, key='R1_SUB')
    k_exe = C3.day_state(exe, key='R1_EXE')
    T3 = C3.T3
    rows = []
    plan = T3.STATE['plan']
    for pub, isa in enumerate(T3.STATE['executed']):
        pi = T3.STATE['order'][pub]
        r = plan[pi]
        ms = T3.candidate_metrics(isa, k_sub, False)
        me = T3.candidate_metrics(isa, k_exe, False)
        rows.append(dict(pub=pub, plan_index=pi, instance=r['instance'], problem=r['problem'], depth=r['depth'],
                         log_esp_submission=ms['log_esp'], log_esp_execution=me['log_esp'],
                         uses_inoperable_submission=bool(ms['uses_inoperable']),
                         uses_inoperable_execution=bool(me['uses_inoperable'])))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / 'historical' / 'r1_submission_vs_execution.csv', index=False)
    d = df.log_esp_execution - df.log_esp_submission
    out['executed_circuits_log_esp'] = dict(n=len(df), mean_submission=float(df.log_esp_submission.mean()),
                                            mean_execution=float(df.log_esp_execution.mean()),
                                            mean_diff_exec_minus_sub=float(d.mean()),
                                            frac_worse_at_execution=float((d < 0).mean()),
                                            uses_inoperable_at_execution=int(df.uses_inoperable_execution.sum()))
    (HERE / 'historical' / 'r1_submission_vs_execution.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
