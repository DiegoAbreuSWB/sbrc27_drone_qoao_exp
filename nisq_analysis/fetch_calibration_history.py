"""Read-only download of ibm_fez calibration snapshots at each physical execution time.

Submits nothing and consumes no QPU time: it only calls backend.properties(datetime=...).
Credentials come from the external key file named in the hardware config, from
IBM_QUANTUM_API_KEY, or from the locally saved Qiskit account; they are never
written to disk or printed.
"""
import json, sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'effectiveness_study'))
from backend_utils import service  # noqa: E402

OUT = Path(__file__).resolve().parent / 'calibration'

# Execution instants taken from runtime_metrics.json of each job ("running" timestamp).
EXECUTIONS = {
    'pilot_offloading': '2026-11-08T01:25:37.462119+00:00',
    'replication_round1': '2026-11-08T07:32:33.518911+00:00',
    'replication_round2': '2026-11-08T07:49:47.722174+00:00',
    'expanded_round1_and_channel_pilot4': '2026-11-09T10:36:41.589759+00:00',
}


def main():
    cfg = json.loads((REPO / 'effectiveness_study/results/hardware/config.json').read_text(encoding='utf-8-sig'))
    try:
        svc = service(cfg)
    except (FileNotFoundError, ValueError):
        # Fall back to the account saved locally by QiskitRuntimeService.save_account().
        from qiskit_ibm_runtime import QiskitRuntimeService
        svc = QiskitRuntimeService()
    backend = svc.backend(cfg['backend'])
    OUT.mkdir(exist_ok=True)
    log = {}
    for name, stamp in list(EXECUTIONS.items()) + [('current_' + datetime.now(timezone.utc).strftime('%Y%m%d'), None)]:
        when = datetime.fromisoformat(stamp) if stamp else None
        props = backend.properties(datetime=when) if when else backend.properties(refresh=True)
        data = props.to_dict()
        path = OUT / f'{name}.json'
        path.write_text(json.dumps(data, default=str, indent=1), encoding='utf-8')
        log[name] = dict(requested_utc=stamp, last_update_date=str(data.get('last_update_date')), file=path.name)
        print(name, '->', data.get('last_update_date'), flush=True)
    (OUT / 'fetch_log.json').write_text(json.dumps(dict(backend=backend.name, fetched_utc=datetime.now(timezone.utc).isoformat(),
                                                        method='IBMBackend.properties(datetime=...) read-only', snapshots=log), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
