"""Thin local driver for EXP-01 / HPC-01.

    python exp01_temporal/run_local.py --profile {smoke,standard,extended} --workers N [--stage all|dev|val|analyze]

* one JSON per task, written atomically (temp file + os.replace) under results/<profile>/tasks/;
  on resume, tasks whose JSON is complete and valid are skipped;
* stage 'dev' -> calibrate (pre-registered rule, DEV only) -> results/<profile>/calibration.json
  (the standard run also freezes it as calibration/standard.json for the extended HPC profile);
* stage 'val' refuses to start without preregistration.json when the profile requires it;
* finally hpc_module.analyze writes results/<profile>/analysis/{tables,statistics,figures}.
"""
import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hpc_module as H  # noqa: E402
from profiles import PROFILES  # noqa: E402

MAX_WORKERS = 4


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_atomic(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def task_path(out, task):
    return out / 'tasks' / f"{task['task_id']}.json"


def load_valid(path: Path, task):
    try:
        d = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if d.get('complete') is True and d.get('task_id') == task['task_id'] and d.get('experiment_id') == H.EXPERIMENT_ID:
        return d
    return None


def _work(args):
    task, cfg = args
    return H.run_task(task, cfg)


def run_stage(name, tasks, cfg, out, workers):
    todo = [t for t in tasks if load_valid(task_path(out, t), t) is None]
    print(f'[{utc()}] stage {name}: {len(tasks)} tasks, {len(tasks) - len(todo)} already complete, {len(todo)} to run',
          flush=True)
    if not todo:
        return
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_work, (t, cfg)): t for t in todo}
        for k, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            res = f.result()
            write_atomic(task_path(out, t), res)
            el = time.time() - t0
            print(f'[{utc()}] {name} {k}/{len(todo)} {t["task_id"]} task_wall={res["wall_s"]:.1f}s '
                  f'elapsed={el / 60:.1f}min eta={el / k * (len(todo) - k) / 60:.1f}min', flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def without_timing(obj):
    """Copy of a calibration without wall-clock times and without the hash that covers them.

    Only the scientific content must match between two runs; `wall_s` changes at every execution.
    """
    if isinstance(obj, dict):
        return {k: without_timing(v) for k, v in obj.items() if k not in ('wall_s', 'sha256')}
    if isinstance(obj, list):
        return [without_timing(v) for v in obj]
    return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profile', required=True, choices=sorted(PROFILES))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--stage', default='all', choices=['all', 'dev', 'val', 'analyze'])
    args = ap.parse_args()
    workers = max(1, min(args.workers, MAX_WORKERS))
    cfg = copy.deepcopy(PROFILES[args.profile])
    out = HERE / 'results' / args.profile
    out.mkdir(parents=True, exist_ok=True)
    started = utc()
    tasks = H.list_tasks(cfg)
    dev = [t for t in tasks if t['stage'] == 'dev']
    val = [t for t in tasks if t['stage'] == 'val']
    cal_path = out / 'calibration.json'

    if dev and args.stage in ('all', 'dev'):
        run_stage('dev', dev, cfg, out, workers)
    cal = None
    if dev and args.stage in ('all', 'dev', 'val', 'analyze'):
        dres = [load_valid(task_path(out, t), t) for t in dev]
        if all(r is not None for r in dres):
            cal = H.calibrate(dres, cfg)
            if cal_path.exists():
                old = json.loads(cal_path.read_text(encoding='utf-8'))
                if without_timing(old) != without_timing(cal):
                    raise SystemExit('calibration differs from the stored one (non-determinism?) - refusing to overwrite')
            else:
                write_atomic(cal_path, cal)
                print(f'[{utc()}] calibration written: ' + json.dumps(
                    {k: dict(chosen=v['chosen_indicator'], thresholds={a: v['thresholds'][a][v['chosen_indicator']]
                                                                       for a in v['thresholds']})
                     for k, v in cal['problems'].items()}), flush=True)
            if args.profile == 'standard':
                frozen = HERE / 'calibration' / 'standard.json'
                if not frozen.exists():
                    write_atomic(frozen, cal)
        del dres
    elif not dev:
        cal = H.load_calibration(cfg)
    if args.stage == 'dev':
        return

    if val and args.stage in ('all', 'val'):
        if cfg.get('requires_prereg') and not (HERE / 'preregistration.json').exists():
            raise SystemExit('preregistration.json missing: write it (prereg.py) before any validation run')
        if cal is None:
            raise SystemExit('no calibration available (run the dev stage first)')
        cfg['calibration'] = cal
        run_stage('val', val, cfg, out, workers)

    results = [load_valid(task_path(out, t), t) for t in tasks]
    missing = [t['task_id'] for t, r in zip(tasks, results) if r is None]
    if missing:
        raise SystemExit(f'{len(missing)} tasks missing; e.g. {missing[:3]}')
    cfg['calibration'] = cal
    print(f'[{utc()}] analyze ({len(results)} task results)', flush=True)
    summary = H.analyze(results, cfg, str(out / 'analysis'))
    prereg = HERE / 'preregistration.json'
    manifest = dict(experiment_id=H.EXPERIMENT_ID, profile=args.profile, workers=workers, stage=args.stage,
                    started_utc=started, finished_utc=utc(), n_tasks=len(tasks), n_dev=len(dev), n_val=len(val),
                    code_sha256={p.name: sha(p) for p in sorted(HERE.glob('*.py'))},
                    preregistration_sha256=sha(prereg) if prereg.exists() else None,
                    calibration_sha256=cal.get('sha256') if cal else None,
                    python=platform.python_version(), platform=platform.platform(),
                    env={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'RAYON_NUM_THREADS')},
                    total_task_wall_s=sum(r['wall_s'] for r in results),
                    label='[SIM-ID] ideal simulation + [CLÁSS] references; no hardware, no IBM Quantum')
    write_atomic(out / 'manifest.json', manifest)
    print(json.dumps(summary, indent=1)[:4000], flush=True)


if __name__ == '__main__':
    main()
