"""Orchestrates the TA4 pipeline: offloading -> channels -> time to solution -> analysis.

  python run_all.py --mode smoke            # minutes, small subsets
  python run_all.py --mode full             # requires preregistration.json (frozen before the run)

Every stage is resumable (JSONL checkpoints); re-running skips finished units.
At most 2 worker processes are used by any stage.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cb_common as C

PY = sys.executable


def stage(cmd, log):
    t = time.perf_counter()
    with open(log, 'a', encoding='utf-8') as f:
        f.write(f'\n=== {C.now()} :: {" ".join(cmd)}\n')
        f.flush()
        r = subprocess.run(cmd, cwd=str(C.HERE), stdout=f, stderr=subprocess.STDOUT,
                           env=dict(__import__('os').environ, PYTHONDONTWRITEBYTECODE='1'))
    el = time.perf_counter() - t
    if r.returncode != 0:
        raise SystemExit(f'stage failed ({r.returncode}): {cmd}; see {log}')
    return el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--skip', default='')
    args = ap.parse_args()
    out = C.RESULTS / args.mode
    out.mkdir(parents=True, exist_ok=True)
    prereg = C.HERE / 'preregistration.json'
    if args.mode == 'full':
        if not prereg.exists():
            raise SystemExit('Full run refused: write and freeze preregistration.json first.')
        pr = C.load_json(prereg)
        if pr.get('frozen_utc') is None:
            raise SystemExit('Full run refused: preregistration.json is not frozen.')
    log = out / 'run_all.log'
    skip = set(args.skip.split(',')) if args.skip else set()
    started = C.now()
    timings = {}
    w = str(min(2, args.workers))
    if 'offloading' not in skip:
        timings['offloading_s'] = stage([PY, '-B', 'offloading_benchmark.py', '--mode', args.mode, '--workers', w], log)
    if 'channels' not in skip:
        timings['channels_s'] = stage([PY, '-B', 'channel_benchmark.py', '--mode', args.mode, '--workers', w], log)
    if 'tts' not in skip:
        timings['time_to_solution_s'] = stage([PY, '-B', str(C.REPO / 'analysis' / 'time_to_solution.py'),
                                               '--bench-mode', args.mode], log)
    if 'analysis' not in skip:
        timings['analysis_s'] = stage([PY, '-B', 'analyze.py', '--mode', args.mode], log)
    C.write_manifest(out, script='classical_benchmark/run_all.py', args=vars(args), seeds='see stage manifests',
                     started_utc=started, ended_utc=C.now(),
                     extra={'stage_wall_s': timings, 'preregistration_sha256': C.sha256(prereg) if prereg.exists() else None})
    print('done', timings)


if __name__ == '__main__':
    sys.exit(main())
