"""EXP-02 step 1-2: read-only probe of the IBM Quantum account. Submits NOTHING (zero QPU).

Records: instances (plan; CRN redacted), usage/quota, accessible backends (+ fractional-gate support),
pending jobs, recent jobs, and for the 7 historical jobs (Nov 7-9, 2026): status, metrics, usage and
the backend properties attached to each job (calibration in force at execution, if the API provides it),
plus a re-download of the results to verify the archived counts (free; no execution).

Usage: python exp02_ibm/probe_account.py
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
from ibm_account import REPO, redact, sanitize, service  # noqa: E402

OUT = HERE / 'account'
HIST = HERE / 'historical'


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, datetime):
        return x.isoformat()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def safe(fn, *a, **k):
    try:
        return fn(*a, **k), None
    except Exception as e:  # noqa: BLE001
        return None, sanitize(f'{type(e).__name__}: {e}')


def old_job_ids():
    rows = list(csv.DictReader(open(REPO / 'docs/audit_parts/ibm_campaigns.csv', encoding='utf-8')))
    return [(r['campaign'], r['job_id'], r['counts_path']) for r in rows]


def main():
    OUT.mkdir(exist_ok=True)
    HIST.mkdir(exist_ok=True)
    rep = dict(probe_utc=now(), submitted_jobs=0)
    svc = service()
    inst, err = safe(svc.instances)
    rep['instances'] = [dict(name=i.get('name'), plan=i.get('plan'), crn=redact(i.get('crn')),
                             tags=i.get('tags'), pricing_type=i.get('pricing_type'))
                        for i in (inst or [])] if inst else None
    rep['instances_error'] = err
    acct, err = safe(svc.active_account)
    rep['active_account'] = ({k: (redact(v) if k in ('instance', 'crn') else v)
                              for k, v in (acct or {}).items() if k in ('channel', 'instance', 'url', 'plans_preference')}
                             if acct else None)
    usage, err = safe(svc.usage)
    rep['usage'] = jsonable({k: (redact(v) if 'crn' in k.lower() or k == 'instance_id' else v)
                             for k, v in (usage or {}).items()}) if usage else None
    rep['usage_error'] = err

    bks, err = safe(svc.backends)
    rep['backends_error'] = err
    rep['backends'] = []
    for b in bks or []:
        st, _ = safe(b.status)
        names = sorted(b.target.operation_names) if b.target is not None else None
        bf, ferr = safe(svc.backend, b.name, use_fractional_gates=True)
        fnames = sorted(bf.target.operation_names) if bf is not None else None
        rep['backends'].append(dict(
            name=b.name, num_qubits=b.num_qubits,
            processor_type=jsonable(getattr(b.configuration(), 'processor_type', None)),
            operational=getattr(st, 'operational', None), pending_jobs=getattr(st, 'pending_jobs', None),
            status_msg=getattr(st, 'status_msg', None), operations=names,
            fractional_operations=fnames, fractional_error=ferr,
            rzz_available=bool(fnames and 'rzz' in fnames)))

    pend, err = safe(svc.jobs, pending=True, limit=50)
    rep['pending_jobs'] = [dict(job_id=j.job_id(), backend=safe(lambda: j.backend().name)[0],
                                status=str(safe(j.status)[0]), created=jsonable(j.creation_date)) for j in (pend or [])]
    rep['pending_error'] = err
    recent, err = safe(svc.jobs, limit=50)
    rep['recent_jobs'] = [dict(job_id=j.job_id(), backend=safe(lambda: j.backend().name)[0],
                               status=str(safe(j.status)[0]), created=jsonable(j.creation_date)) for j in (recent or [])]
    rep['recent_error'] = err

    # historical jobs
    rep['historical'] = []
    for campaign, jid, counts_path in old_job_ids():
        h = dict(campaign=campaign, job_id=jid)
        job, err = safe(svc.job, jid)
        h['retrieve_error'] = err
        if job is not None:
            h['status'] = str(safe(job.status)[0])
            m, h['metrics_error'] = safe(job.metrics)
            h['metrics'] = jsonable(m)
            u, h['usage_error'] = safe(job.usage)
            h['usage_seconds'] = jsonable(u)
            props, perr = safe(job.properties)
            h['properties_error'] = perr
            if props is not None:
                pd = props.to_dict() if hasattr(props, 'to_dict') else props
                f = HIST / f'job_{jid}_properties.json'
                f.write_text(json.dumps(jsonable(pd), indent=1), encoding='utf-8')
                h['properties_file'] = str(f.relative_to(REPO)).replace('\\', '/')
                h['properties_last_update'] = jsonable(pd.get('last_update_date') if isinstance(pd, dict) else None)
            # verify archived counts against a fresh (free) download of the result
            res, rerr = safe(job.result)
            h['result_error'] = rerr
            if res is not None:
                try:
                    fresh = []
                    for pub in res:
                        data = pub.data
                        reg = next(iter(data.keys())) if hasattr(data, 'keys') else None
                        fresh.append(getattr(data, reg).get_counts() if reg else None)
                    f = HIST / f'job_{jid}_counts_redownloaded.json'
                    f.write_text(json.dumps(fresh), encoding='utf-8')
                    h['redownloaded_pubs'] = len(fresh)
                    h['redownloaded_file'] = str(f.relative_to(REPO)).replace('\\', '/')
                except Exception as e:  # noqa: BLE001
                    h['redownload_parse_error'] = sanitize(f'{type(e).__name__}: {e}')
        rep['historical'].append(h)
    f = OUT / f'probe_{rep["probe_utc"].replace(":", "")}.json'
    f.write_text(json.dumps(rep, indent=1), encoding='utf-8')
    print('written', f.relative_to(REPO))
    print(json.dumps(dict(instances=rep['instances'], usage=rep['usage'], usage_error=rep['usage_error'],
                          backends=[(b['name'], b['num_qubits'], b['operational'], b['pending_jobs'], b['rzz_available'])
                                    for b in rep['backends']],
                          pending=rep['pending_jobs'], n_recent=len(rep['recent_jobs']),
                          historical=[(h['campaign'][:40], h.get('status'), h.get('retrieve_error'),
                                       h.get('properties_last_update'), h.get('properties_error'),
                                       h.get('redownloaded_pubs'), h.get('usage_seconds')) for h in rep['historical']]),
                     indent=1))


if __name__ == '__main__':
    try:
        main()
    except Exception:  # noqa: BLE001
        print(sanitize(traceback.format_exc()))
        sys.exit(1)
