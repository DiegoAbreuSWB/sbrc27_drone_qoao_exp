"""Thin local driver for EXP-03 / HPC-02.

  python run_local.py --profile {smoke,standard,extended} --workers N [--analyze-only] [--parts ref pipe]

* one JSON per task, written atomically (temp file + os.replace) to results/<profile>/tasks/;
* on resume, tasks whose JSON is complete and valid (status 'ok', matching task_id and params)
  are skipped;
* then hpc_module.analyze(...) writes results/<profile>/analysis/{tables,statistics,figures}.
The evaluation profiles refuse to start without preregistration.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from exp03_offloading import hpc_module as H  # noqa: E402
from exp03_offloading.profiles import PROFILES  # noqa: E402


def write_atomic(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def valid_result(path: Path, task: dict) -> bool:
    try:
        r = json.loads(path.read_text(encoding='utf-8'))
    except Exception:  # noqa: BLE001
        return False
    return r.get('status') == 'ok' and r.get('task_id') == task['task_id'] and r.get('params') == task['params']


def _work(task, cfg):
    t = time.perf_counter()
    try:
        return task['task_id'], H.run_task(task, cfg), None, time.perf_counter() - t
    except Exception:  # noqa: BLE001
        return task['task_id'], None, traceback.format_exc(), time.perf_counter() - t


def cost_key(task):
    n = task['instance']['n']
    return -(n * (3 if task['part'] == 'pipe' else 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', required=True, choices=sorted(PROFILES))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--parts', nargs='*', default=['ref', 'pipe'])
    args = ap.parse_args()
    cfg = dict(PROFILES[args.profile], profile=args.profile)
    if cfg['cohort'] == 'eval' and not (HERE / 'preregistration.json').exists():
        raise SystemExit('preregistration.json must exist before an evaluation profile runs')
    root = HERE / 'results' / args.profile
    tdir = root / 'tasks'
    tasks = H.list_tasks(cfg)
    workers = max(1, min(4, args.workers))
    t0 = time.perf_counter()
    if not args.analyze_only:
        todo = [t for t in tasks if t['part'] in args.parts and not valid_result(tdir / f"{t['task_id']}.json", t)]
        print(f'[{time.strftime("%H:%M:%S")}] profile={args.profile} tasks={len(tasks)} todo={len(todo)} '
              f'workers={workers}', flush=True)
        todo.sort(key=cost_key)
        failures = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_work, t, cfg) for t in todo]
            done = 0
            for f in as_completed(futs):
                tid, res, err, el = f.result()
                done += 1
                if err:
                    failures += 1
                    print(f'[{time.strftime("%H:%M:%S")}] FAILED {tid} ({el:.1f}s)\n{err}', flush=True)
                    continue
                write_atomic(tdir / f'{tid}.json', res)
                print(f'[{time.strftime("%H:%M:%S")}] {done}/{len(todo)} {tid} {el:.1f}s', flush=True)
        if failures:
            print(f'{failures} task(s) failed; analysis uses the completed tasks only', flush=True)
    results = []
    for t in tasks:
        p = tdir / f"{t['task_id']}.json"
        if valid_result(p, t):
            results.append(json.loads(p.read_text(encoding='utf-8')))
    print(f'[{time.strftime("%H:%M:%S")}] analysing {len(results)}/{len(tasks)} task results', flush=True)
    summary = H.analyze(results, cfg, str(root / 'analysis'))
    write_atomic(root / 'run_summary.json', dict(profile=args.profile, tasks=len(tasks), completed=len(results),
                                                 wall_s=time.perf_counter() - t0, summary_keys=sorted(summary)))
    print(f'[{time.strftime("%H:%M:%S")}] done in {time.perf_counter() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
