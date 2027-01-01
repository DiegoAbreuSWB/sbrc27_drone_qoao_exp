"""EXP-02: physical validation of calibration-aware circuit selection (C3) on IBM hardware, Open Plan.

Commands (run from the repo root):
  plan    --tag D1 [--workers 2]
      Compiles every arm on the CURRENT calibration of the backend.
      Writes exp02_ibm/runs/<tag>/{plan.json, circuits.qpy, circuits_qasm3.json, calibration_at_planning.json}.
      Zero QPU.
  submit  --tag D1 --approved-qpu-seconds X
      ONE SamplerV2 job, after all budget gates pass:
      - usage re-check;
      - ledger;
      - per-date cap;
      - 20% reserve;
      - calibration unchanged since planning.
  collect --tag D1
      Retrieves status/results/metrics/usage/properties at execution for a submitted job.
      NEVER resubmits.
  status
      Prints the ledger and the live usage.

Replication on another date (E4), tag D2 (pre-declared 2026-12-14, before any D1 result was read):
  - subset: the 5 offloading and 5 channel instances first in sorted instance name -> 40 logical circuits;
  - arms: the 6 arms recompiled on the D2 calibration + the D1 physical circuits of C_esp_cz and D_esp_frac
    re-executed unchanged ('*_staleD1': selection made with the older calibration);
  - submit refuses on the same UTC date as the D1 execution, and before D1 was collected.
  Command: python exp02_ibm/campaign.py plan --tag D2 && python exp02_ibm/campaign.py submit --tag D2 --approved-qpu-seconds 150

Arms per logical circuit (the 80 R1 logical circuits with p >= 1; same angles, same shots, basic execution: no DD,
no twirling, so that fractional gates are valid in every arm):
  A_S0             R1 ISA circuit exactly as executed in Nov/2026 (prefix layout q0-q7)
  B_default_cz     Qiskit preset opt 3, seed 0, CZ only, today's target (inoperable elements removed) = C3 study
                   'preset_o3_s0'
  Bf_default_frac  same with fractional RZZ                                                    = 'frac_o3_s0'
  C_esp_cz         C3 frozen rule: max log ESP over the CZ-only candidate pool (frozen_selector.json)
  D_esp_frac       max log ESP over the full pool (CZ + fractional candidates)
  E_dur_frac       min estimated duration over the full pool
plus E1: the 40 R1 p = 0 circuits as executed (with A_S0 this is the full frozen R1 replay, 120 circuits),
plus readout calibration: all-0 / all-1 / 8 random product states on the union of measured qubits (4096 shots).
Physically identical circuits (same OpenQASM 3 text) are executed once and shared between arms (recorded).
"""
from __future__ import annotations

import os

os.environ.setdefault('RAYON_NUM_THREADS', '1')

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'nisq_analysis'))
sys.path.insert(0, str(REPO / 'effectiveness_study'))
from ibm_account import redact, sanitize, service  # noqa: E402

BACKEND = 'ibm_fez'
SHOTS = 1024
REM_SHOTS = 4096
S_PER_CIRCUIT = 35.0 / 120          # measured in R1 (1024 shots, ibm_fez), see ibm_campaign/e1_e2.py
MARGIN = 1.3
TOTAL_PLANNED_CAP = 400.0           # user: planned total for new submissions <= 400 s incl. margins
RESERVE_FRACTION = 0.20             # keep >= 20% of the available quota
DATE_CAP = {'D1': 250.0, 'D2': 150.0}  # E1+E2+E3 (50+100+100) on date 1; E4 replication (150) on date 2
LEDGER = HERE / 'budget_ledger.json'
RUNS = HERE / 'runs'
ARMS = ['A_S0', 'B_default_cz', 'Bf_default_frac', 'C_esp_cz', 'D_esp_frac', 'E_dur_frac']


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding='utf-8')
    os.replace(tmp, path)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def ledger():
    return load(LEDGER) if LEDGER.exists() else dict(entries=[], total_planned_cap_s=TOTAL_PLANNED_CAP,
                                                      reserve_fraction=RESERVE_FRACTION, date_caps=DATE_CAP)


# --------------------------------------------------------------------------------------------- compile (workers)
_W = {}


def _init_worker(props, key):
    os.environ['RAYON_NUM_THREADS'] = '1'
    import c3_select as C3
    C3.day_state(C3.calibration_from_properties(props), key=key)
    _W.update(C3=C3, key=key)


def _arms_for(plan_index):
    """Compile the full candidate pool of one logical circuit on today's calibration and pick every arm."""
    C3 = _W['C3']
    T3 = C3.T3
    key = _W['key']
    pub = T3.STATE['order'].index(plan_index)
    t0 = time.perf_counter()
    df, compiled = C3.pool_metrics(pub, key, True)
    frac = df.candidate.map(T3.is_frac_name)
    picks = {}
    picks['C_esp_cz'] = C3.apply_rule(df[~frac], dict(selector='sel_esp')).candidate
    picks['D_esp_frac'] = C3.apply_rule(df, dict(selector='sel_esp')).candidate
    picks['E_dur_frac'] = C3.apply_rule(df, dict(selector='sel_min_duration')).candidate
    ok = df[df.error.isna() & ~df.uses_inoperable.astype(bool) & (df.unknown_ops == 0)]
    for arm, cand in (('B_default_cz', 'preset_o3_s0'), ('Bf_default_frac', 'frac_o3_s0')):
        picks[arm] = cand if cand in set(ok.candidate) else None
    rows = {}
    for arm, cand in picks.items():
        if cand is None:
            rows[arm] = dict(candidate=None, error='default candidate invalid on today target')
            continue
        r = df[df.candidate == cand].iloc[0].to_dict()
        rows[arm] = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
    # arm A: the R1 ISA circuit as executed, evaluated under today's calibration
    executed = T3.STATE['executed'][pub] if isinstance(T3.STATE['executed'], list) else T3.STATE['executed'][plan_index]
    mA = T3.candidate_metrics(executed, key, False)
    rows['A_S0'] = dict(candidate='S0_executed', family='executed', **mA)
    circuits = {arm: compiled[c] for arm, c in picks.items() if c is not None}
    circuits['A_S0'] = executed
    from qiskit import qpy  # serialize for transport back to the parent
    import io
    blobs = {}
    for arm, qc in circuits.items():
        buf = io.BytesIO()
        qpy.dump(qc, buf)
        blobs[arm] = buf.getvalue()
    pool_summary = df[['candidate', 'family', 'error', 'uses_inoperable', 'unknown_ops', 'two_qubit', 'depth_2q',
                       'duration_us', 'log_esp']].to_dict('records') if 'duration_us' in df else df.to_dict('records')
    return plan_index, rows, blobs, pool_summary, time.perf_counter() - t0


# --------------------------------------------------------------------------------------------- plan
def plan(tag, workers):
    from qiskit import qasm3, qpy
    import io
    out = RUNS / tag
    if (out / 'job.json').exists():
        raise SystemExit(f'{tag} already submitted; planning again would overwrite the evidence.')
    svc = service()
    backend = svc.backend(BACKEND, use_fractional_gates=True)
    props = backend.properties(refresh=True).to_dict()
    props = json.loads(json.dumps(props, default=str))
    save(out / 'calibration_at_planning.json', props)
    cal_last_update = props.get('last_update_date')
    sys.path.insert(0, str(REPO / 'ibm_campaign'))
    import e1_e2 as E
    rows = E.load(E.H / 'plan.json')
    byidx = E.r1_circuits_by_plan_index()
    logical = [i for i, r in enumerate(rows) if int(r['depth']) >= 1]
    p0 = [i for i, r in enumerate(rows) if int(r['depth']) == 0]
    replication = tag != 'D1'
    if replication:  # E4 subset rule, fixed before D1 results (see module docstring)
        keep = set()
        for prob in ('offloading', 'channels'):
            keep |= set(sorted({rows[i]['instance'] for i in logical if rows[i]['problem'] == prob})[:5])
        logical = [i for i in logical if rows[i]['instance'] in keep]
        p0 = []
    key = f'EXP02_{tag}'
    t0 = time.perf_counter()
    results = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(props, key)) as ex:
        for pi, arm_rows, blobs, pool, dt in ex.map(_arms_for, logical):
            results[pi] = (arm_rows, blobs, pool, dt)
            print(f'[{len(results)}/{len(logical)}] plan index {pi}: {dt:.1f}s '
                  f'C={arm_rows["C_esp_cz"].get("candidate")} D={arm_rows["D_esp_frac"].get("candidate")} '
                  f'E={arm_rows["E_dur_frac"].get("candidate")}', flush=True)
    # unique physical circuits
    unique, uniq_meta, mapping = [], [], []
    seen = {}

    def add(qc, label):
        text = qasm3.dumps(qc)
        h = sha_bytes(text.encode())
        if h not in seen:
            seen[h] = len(unique)
            unique.append(qc)
            uniq_meta.append(dict(sha256_qasm3=h, first_label=label, qasm3=text))
        return seen[h]

    for pi in logical:
        arm_rows, blobs, _, _ = results[pi]
        for arm in ARMS:
            if arm not in blobs:
                mapping.append(dict(plan_index=pi, arm=arm, unique_index=None, **{'note': 'arm unavailable'}))
                continue
            qc = qpy.load(io.BytesIO(blobs[arm]))[0]
            u = add(qc, f'{arm}:{pi}')
            mapping.append(dict(plan_index=pi, arm=arm, unique_index=u, metrics=arm_rows[arm]))
    if replication:  # stale arms: D1 physical circuits re-executed unchanged
        d1 = load(RUNS / 'D1' / 'plan.json')
        with (RUNS / 'D1' / 'circuits.qpy').open('rb') as f:
            d1c = qpy.load(f)
        d1pos = {u: k for k, u in enumerate(d1['submission_order'])}
        _init_worker(props, key)
        T3 = _W['C3'].T3
        for pi in logical:
            for arm in ('C_esp_cz', 'D_esp_frac'):
                e = next(x for x in d1['mapping'] if x['plan_index'] == pi and x['arm'] == arm)
                qc = d1c[d1pos[e['unique_index']]]
                is_frac = any(i.operation.name == 'rzz' for i in qc.data)
                mt = T3.candidate_metrics(qc, key, is_frac)
                u = add(qc, f'{arm}_staleD1:{pi}')
                mapping.append(dict(plan_index=pi, arm=f'{arm}_staleD1', unique_index=u,
                                    metrics=dict(candidate=e['metrics'].get('candidate'), selected_on='D1', **mt)))
    for pi in p0:  # E1 completion: R1 p = 0 circuits as executed
        u = add(byidx[pi], f'E1_p0:{pi}')
        mapping.append(dict(plan_index=pi, arm='E1_p0', unique_index=u))
    # live-target ISA check (fractional backend target includes cz and rzz)
    import c3_select as C3
    violations = {i: C3.isa_violations(qc, backend.target) for i, qc in enumerate(unique)}
    violations = {i: v for i, v in violations.items() if v}
    # readout calibration circuits on the union of measured qubits
    import common as CM
    measured = sorted({q for qc in unique for q in CM.measured_physical_qubits(qc)})
    rem = E.rem_circuits(measured, seed=9800500)
    order = np.random.default_rng(9800000 + int(tag.lstrip('D') or 0)).permutation(len(unique)).tolist()
    n_units = len(unique) + len(rem) * REM_SHOTS / SHOTS
    est = n_units * S_PER_CIRCUIT
    buf = io.BytesIO()
    qpy.dump([unique[i] for i in order] + [c for _, c in rem], buf)
    (out / 'circuits.qpy').write_bytes(buf.getvalue())
    save(out / 'circuits_qasm3.json', [dict(unique_index=i, **m) for i, m in enumerate(uniq_meta)])
    pools = {pi: results[pi][2] for pi in logical}
    save(out / 'candidate_pools.json', pools)
    import qiskit
    import qiskit_ibm_runtime
    p = dict(tag=tag, created_utc=now(), backend=BACKEND, use_fractional_gates=True,
             calibration_last_update_at_planning=cal_last_update, shots=SHOTS, rem_shots=REM_SHOTS,
             arms=ARMS, logical_plan_indices=logical, e1_p0_plan_indices=p0,
             logical_params={i: dict(problem=rows[i].get('problem'), instance=rows[i].get('instance'),
                                     ansatz=rows[i].get('ansatz'), depth=rows[i]['depth'],
                                     gammas=rows[i]['gammas'], betas=rows[i]['betas']) for i in logical + p0},
             unique_circuits=len(unique), submission_order=order, rem_states=[s for s, _ in rem], rem_qubits=measured,
             mapping=mapping, live_target_isa_violations={str(k): v for k, v in violations.items()},
             qpu_estimate_s=round(est, 1), qpu_estimate_with_margin_s=round(est * MARGIN, 1),
             estimate_basis=f'{S_PER_CIRCUIT:.4f} s per 1024-shot circuit (R1); REM counted as 4 units each',
             options=dict(dynamical_decoupling=False, twirling=False),
             compile_wall_s=round(time.perf_counter() - t0, 1), workers=workers,
             circuits_qpy_sha256=sha_bytes((out / 'circuits.qpy').read_bytes()),
             code_sha256={f.name: sha_bytes(f.read_bytes()) for f in
                          [Path(__file__), REPO / 'nisq_analysis/c3_select.py', REPO / 'nisq_analysis/transpilation_study_v3.py',
                           REPO / 'nisq_analysis/swapnet.py', REPO / 'nisq_analysis/common.py']},
             versions=dict(qiskit=qiskit.__version__, qiskit_ibm_runtime=qiskit_ibm_runtime.__version__,
                           python=sys.version.split()[0]),
             env=dict(RAYON_NUM_THREADS=os.environ.get('RAYON_NUM_THREADS')))
    save(out / 'plan.json', p)
    dup = len(mapping) - len(unique)
    print(f'{tag}: {len(unique)} unique circuits ({dup} arm entries shared) + {len(rem)} REM; '
          f'ISA violations on live target: {len(violations)}; QPU ~{est:.1f} s ({est * MARGIN:.1f} s with margin)')
    return p


# --------------------------------------------------------------------------------------------- budget gate
def usage_now(svc):
    u = svc.usage()
    return dict(consumed_s=u.get('usage_consumed_seconds'), limit_s=u.get('usage_limit_seconds'),
                remaining_s=u.get('usage_remaining_seconds'), limit_reached=u.get('usage_limit_reached'),
                period=u.get('usage_period'), instance=redact(u.get('instance_id')))


def gate(svc, tag, est_margin, approved):
    led = ledger()
    if approved is None or approved < est_margin:
        raise SystemExit(f'Refusing: estimate with margin {est_margin:.1f} s exceeds --approved-qpu-seconds {approved}.')
    if est_margin > DATE_CAP.get(tag, 0):
        raise SystemExit(f'Refusing: {est_margin:.1f} s exceeds the {tag} cap {DATE_CAP.get(tag)} s.')
    planned = sum(e['planned_with_margin_s'] for e in led['entries'] if e.get('status') != 'not_submitted')
    if planned + est_margin > TOTAL_PLANNED_CAP:
        raise SystemExit(f'Refusing: cumulative planned {planned + est_margin:.1f} s > {TOTAL_PLANNED_CAP} s.')
    pend = svc.jobs(pending=True, limit=50)
    if pend:
        raise SystemExit(f'Refusing: {len(pend)} pending job(s) on the account; collect them first.')
    u = usage_now(svc)
    if u['limit_s'] is None or u['remaining_s'] is None:
        raise SystemExit('Refusing: quota could not be determined from the API.')
    if u['remaining_s'] - est_margin < RESERVE_FRACTION * u['limit_s']:
        raise SystemExit(f'Refusing: remaining {u["remaining_s"]} s - {est_margin:.1f} s would leave less than '
                         f'{RESERVE_FRACTION:.0%} of {u["limit_s"]} s.')
    return led, u


def submit(tag, approved):
    from qiskit import qpy
    from qiskit_ibm_runtime import SamplerV2
    out = RUNS / tag
    if (out / 'job.json').exists() or (out / 'submission_started.json').exists():
        raise SystemExit(f'{tag} already submitted (or an ambiguous attempt exists): use collect.')
    p = load(out / 'plan.json')
    if tag != 'D1':
        st1 = load(RUNS / 'D1' / 'status.json') if (RUNS / 'D1' / 'status.json').exists() else {}
        run1 = (st1.get('timestamps') or {}).get('running')
        if not run1:
            raise SystemExit('Refusing: D1 has not been collected (no execution timestamp).')
        if run1[:10] == datetime.now(timezone.utc).strftime('%Y-%m-%d'):
            raise SystemExit(f'Refusing: D1 executed on {run1[:10]} (UTC), today; replication needs another date.')
    svc = service()
    led, u = gate(svc, tag, p['qpu_estimate_with_margin_s'], approved)
    backend = svc.backend(BACKEND, use_fractional_gates=True)
    props = json.loads(json.dumps(backend.properties(refresh=True).to_dict(), default=str))
    if props.get('last_update_date') != p['calibration_last_update_at_planning']:
        raise SystemExit(f'Refusing: calibration changed since planning ({p["calibration_last_update_at_planning"]} -> '
                         f'{props.get("last_update_date")}); run plan again.')
    save(out / 'calibration_at_submission.json', props)
    with (out / 'circuits.qpy').open('rb') as f:
        circs = qpy.load(f)
    n_main = p['unique_circuits']
    pubs = [(c, None, SHOTS) for c in circs[:n_main]] + [(c, None, REM_SHOTS) for c in circs[n_main:]]
    save(out / 'submission_started.json', dict(utc=now(), usage_before=u))
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    job = sampler.run(pubs)
    meta = dict(job_id=job.job_id(), backend=backend.name, use_fractional_gates=True, submitted_utc=now(),
                pubs=len(pubs), main_pubs=n_main, rem_pubs=len(pubs) - n_main, shots=SHOTS, rem_shots=REM_SHOTS,
                options=dict(dynamical_decoupling=False, twirling_gates=False, twirling_measure=False),
                usage_before=u, qpu_estimate_s=p['qpu_estimate_s'], qpu_estimate_with_margin_s=p['qpu_estimate_with_margin_s'],
                circuits_qpy_sha256=p['circuits_qpy_sha256'])
    save(out / 'job.json', meta)
    led['entries'].append(dict(tag=tag, job_id=job.job_id(), submitted_utc=meta['submitted_utc'], status='submitted',
                               planned_s=p['qpu_estimate_s'], planned_with_margin_s=p['qpu_estimate_with_margin_s'],
                               usage_before=u))
    save(LEDGER, led)
    print('submitted', tag, job.job_id())


# --------------------------------------------------------------------------------------------- collect
def collect(tag):
    out = RUNS / tag
    meta = load(out / 'job.json')
    svc = service()
    job = svc.job(meta['job_id'])
    st = str(job.status()).split('.')[-1]
    info = dict(checked_utc=now(), status=st)
    if st in ('DONE', 'COMPLETED'):
        res = job.result()
        counts = []
        for pub in res:
            data = pub.data
            reg = list(data.keys())[0]
            counts.append(getattr(data, reg).get_counts())
        save(out / 'counts_raw.json', counts)
        info['pubs_returned'] = len(counts)
        met = job.metrics()
        save(out / 'job_metrics.json', met)
        try:
            info['usage_quantum_seconds'] = job.usage()
        except Exception as e:  # noqa: BLE001
            info['usage_error'] = sanitize(repr(e))
        ts = (met.get('timestamps') or {})
        info['timestamps'] = ts
        if ts.get('running'):
            when = datetime.fromisoformat(ts['running'].replace('Z', '+00:00'))
            props = svc.backend(BACKEND).properties(datetime=when)
            save(out / 'calibration_at_execution.json', json.loads(json.dumps(props.to_dict(), default=str)) if props else None)
        info['usage_after'] = usage_now(svc)
        led = ledger()
        for e in led['entries']:
            if e.get('job_id') == meta['job_id']:
                e.update(status='done', consumed_s=info.get('usage_quantum_seconds'), timestamps=ts,
                         usage_after=info['usage_after'])
        save(LEDGER, led)
    elif st in ('ERROR', 'CANCELLED'):
        info['error_message'] = sanitize(str(job.error_message()))
    save(out / 'status.json', info)
    print(tag, json.dumps({k: info.get(k) for k in ('status', 'pubs_returned', 'usage_quantum_seconds')}))


def status():
    svc = service()
    print(json.dumps(dict(ledger=ledger(), usage=usage_now(svc),
                          pending=[j.job_id() for j in svc.jobs(pending=True, limit=50)]), indent=1, default=str))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['plan', 'submit', 'collect', 'status'])
    ap.add_argument('--tag', default='D1')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--approved-qpu-seconds', type=float, default=None)
    a = ap.parse_args()
    try:
        if a.command == 'plan':
            plan(a.tag, a.workers)
        elif a.command == 'submit':
            submit(a.tag, a.approved_qpu_seconds)
        elif a.command == 'collect':
            collect(a.tag)
        else:
            status()
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        print(sanitize(traceback.format_exc()))
        sys.exit(1)
