"""EXP-02: try to recover ibm_fez calibrations in force at the EXECUTION times of the Nov 7-9, 2026 jobs.

Uses IBMBackend.properties(datetime=...) (historical properties API; zero QPU). The archived snapshots were
taken at SUBMISSION; this script never replaces them. It stores what the API returns at each execution
timestamp and compares last_update_date with the archived snapshot, keeping the three notions apart:
calibration at submission (archived), calibration at execution (this script, if available),
current calibration (separate file).

Usage: python exp02_ibm/fetch_historical_calibration.py
"""
from __future__ import annotations

import csv
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ibm_account import REPO, sanitize, service  # noqa: E402

OUT = HERE / 'historical'


def parse(ts):
    return datetime.fromisoformat(ts.replace('Z', '+00:00'))


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, datetime):
        return x.isoformat()
    return x if isinstance(x, (str, int, float, bool)) or x is None else str(x)


def main():
    OUT.mkdir(exist_ok=True)
    svc = service()
    bk = svc.backend('ibm_fez')
    rows = list(csv.DictReader(open(REPO / 'docs/audit_parts/ibm_campaigns.csv', encoding='utf-8')))
    summary = dict(fetched_utc=datetime.now(timezone.utc).isoformat(), backend='ibm_fez', submitted_jobs=0, entries=[])
    cur = bk.properties(refresh=True)
    cd = cur.to_dict()
    (OUT / 'ibm_fez_properties_current.json').write_text(json.dumps(jsonable(cd), indent=1), encoding='utf-8')
    summary['current_last_update'] = jsonable(cd.get('last_update_date'))
    for r in rows:
        e = dict(campaign=r['campaign'], job_id=r['job_id'], running_utc=r['running_utc'],
                 archived_snapshot_last_update=r['calibration_last_update'])
        try:
            when = parse(r['running_utc'])
            p = bk.properties(datetime=when)
            if p is None:
                e['result'] = 'API returned None'
            else:
                d = p.to_dict()
                lu = jsonable(d.get('last_update_date'))
                f = OUT / f'ibm_fez_properties_at_execution_{r["job_id"]}.json'
                f.write_text(json.dumps(jsonable(d), indent=1), encoding='utf-8')
                e.update(result='ok', file=str(f.relative_to(REPO)).replace('\\', '/'), execution_calibration_last_update=lu,
                         same_as_current=(lu == summary['current_last_update']))
        except Exception as ex:  # noqa: BLE001
            e['result'] = sanitize(f'{type(ex).__name__}: {ex}')
        summary['entries'].append(e)
        print(json.dumps({k: e.get(k) for k in ('campaign', 'running_utc', 'archived_snapshot_last_update',
                                                 'execution_calibration_last_update', 'result', 'same_as_current')}))
    (OUT / 'historical_calibration_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print('current last_update', summary['current_last_update'])


if __name__ == '__main__':
    try:
        main()
    except Exception:  # noqa: BLE001
        print(sanitize(traceback.format_exc()))
        sys.exit(1)
