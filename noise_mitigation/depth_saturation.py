"""Phase 6 / T18: where does QAOA quality peak in p under each noise level?

For every SBRC hardware-plan instance (10 offloading coupled_v2 n=8, 10 channels n=6) and
p = 0..5 with two angle schemes (LR ramp; ideal-sim optimized, see angles.py), the logical
circuit is compiled noise-aware (opt. 3, S5 Target without inoperable elements, best of 3
seeds by ESP), scheduled ALAP with explicit idle delays, compacted to its active qubits and
evaluated EXACTLY (density matrix, no shot noise) under the noise models of
nm_core.NOISE_SPECS: ideal [SIM-ID], S5_full / S5_gate_only / single channels [SIM-R],
lambda < 1 [PROJ], lambda > 1 [SIM-R-sens].

Resumable: finished circuits are appended to <out>/checkpoint.jsonl.
Usage: python depth_saturation.py [--smoke] [--workers 4] [--analyze-only]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nm_core as K  # noqa: E402

SMOKE_MODELS = ['ideal', 'S5_full', 'S5_gate_only', 'lam0.1', 'dep2q_only', 'readout_only']
STATE = {}


def setup(models):
    STATE['dev'] = K.Device('S5')
    STATE['builder'] = K.NoiseBuilder(STATE['dev'])
    STATE['insts'] = {i.name: i for i in K.hardware_plan_instances()}
    STATE['models'] = models


def resources(isa, sch, cp, dev):
    n1 = sum(1 for i in isa.data if i.operation.name in ('sx', 'x'))
    used = [tuple(sorted(e)) for e in K.C.two_qubit_edges(isa)]
    eff_idle = 0
    first = {}
    for name_inst, s, d in zip(cp.circuit.data, cp.starts, cp.durations):
        qs = [cp.circuit.find_bit(q).index for q in name_inst.qubits]
        if name_inst.operation.name == 'delay':
            if qs[0] in first:
                eff_idle += d
        else:
            for q in qs:
                first.setdefault(q, s)
    phys = K.C.measured_physical_qubits(isa)
    return dict(n2q=K.two_qubit_count(isa), n1q=n1, depth_isa=isa.depth(lambda x: x.operation.name != 'barrier'),
                duration_ns=K.duration_ns(cp, dev), idle_ns_effective=float(eff_idle * dev.dt * 1e9),
                active_qubits=len(cp.phys), log_esp=dev.log_esp(isa, phys),
                mean_cz_error_used=float(np.mean([dev.cal.cz[e] for e in used])) if used else 0.0,
                physical_qubits=' '.join(map(str, cp.phys)), measured_physical=' '.join(map(str, phys)))


def process(task):
    t0 = time.time()
    dev, builder = STATE['dev'], STATE['builder']
    inst = STATE['insts'][task['instance']]
    g, b = task['gammas'], task['betas']
    logical = K.qa.circuit(inst.model, g, b, None, measure=True)
    isa = K.compile_noise_aware(logical, dev)
    sch = K.schedule(isa, dev)
    cp = K.compact(sch, dev, scheduled=True)
    ideal = K.ideal_probs_logical(inst, g, b)
    tv_eq = float(0.5 * np.abs(K.ideal_probs_compact(cp) - ideal).sum())
    # Tolerance 1e-4 (was 1e-6, then 1e-5): Qiskit UnitarySynthesis drops near-identity two-qubit blocks
    # (|theta| ~ 1e-5) and the deviation accumulates with depth (observed 1.15e-5 at p=5). A real
    # non-equivalence gives TV >> 1e-3; the 1024-shot noise floor is ~3e-2. tv_noiseless is stored per row.
    assert tv_eq < 1e-4, f'compiled circuit not equivalent: {tv_eq}'
    res = resources(isa, sch, cp, dev)
    im = K.quality_metrics(ideal, inst, ideal)
    rows = []
    for name in STATE['models']:
        spec = K.NOISE_SPECS[name]
        p = K.simulate(cp, spec, builder)
        m = K.quality_metrics(p, inst, ideal)
        rows.append(dict(instance=inst.name, problem=inst.problem, family=inst.family, scheme=task['scheme'],
                         depth=task['depth'], model=name, label=spec.label, lam=spec.lam, **m,
                         ideal_p_quality5=im['p_quality5'], ideal_energy_quality=im['energy_quality'],
                         uniform_p_quality5=float(inst.good_mask().mean()), tv_noiseless_check=tv_eq,
                         log_esp_lambda=dev.log_esp(isa, K.C.measured_physical_qubits(isa), spec.lam), **res))
    return task['key'], rows, time.time() - t0


def build_tasks(angles):
    tasks = []
    seen0 = set()
    for r in angles['rows']:
        tasks.append(dict(key=f"{r['instance']}|{r['scheme']}|{r['depth']}", instance=r['instance'],
                          scheme=r['scheme'], depth=r['depth'], gammas=r['gammas'], betas=r['betas']))
        if r['instance'] not in seen0:
            seen0.add(r['instance'])
            tasks.append(dict(key=f"{r['instance']}|p0|0", instance=r['instance'], scheme='p0', depth=0,
                              gammas=[], betas=[]))
    # heavy circuits first for better load balance
    return sorted(tasks, key=lambda t: (-t['depth'], t['instance'].startswith('offloading')))


def run(out, angles, models, workers):
    ck = out / 'checkpoint.jsonl'
    done = {}
    if ck.exists():
        for line in ck.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            done[item['key']] = item['rows']
    tasks = [t for t in build_tasks(angles) if t['key'] not in done]
    print(f'{len(done)} circuits from checkpoint, {len(tasks)} to run, {workers} workers', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=setup, initargs=(models,)) as pool:
        for k, (key, rows, dt) in enumerate(pool.map(process, tasks), 1):
            done[key] = rows
            with ck.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(key=key, rows=rows)) + '\n')
            print(f'[{k}/{len(tasks)}] {key} {dt:.1f}s total {time.time() - t0:.0f}s', flush=True)
    d = pd.DataFrame([r for rows in done.values() for r in rows])
    d.to_csv(out / 'per_circuit.csv', index=False)
    return d


# ---------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------
def curves_with_p0(d):
    """Attach the shared p=0 rows to each angle scheme."""
    p0 = d[d.scheme == 'p0']
    parts = [d[d.scheme != 'p0']]
    for s in sorted(set(d.scheme) - {'p0'}):
        parts.append(p0.assign(scheme=s))
    return pd.concat(parts, ignore_index=True)


def peak_table(c, metric='p_quality5'):
    rows = []
    for (inst, scheme, model), g in c.groupby(['instance', 'scheme', 'model']):
        g = g.sort_values('depth')
        vals = g[metric].to_numpy()
        best = int(g.depth.to_numpy()[int(np.argmax(vals - 1e-12 * g.depth.to_numpy()))])
        rows.append(dict(instance=inst, problem=g.problem.iloc[0], family=g.family.iloc[0], scheme=scheme,
                         model=model, label=g.label.iloc[0], metric=metric, p_star=best,
                         value_at_peak=float(vals.max()), value_p5=float(g[g.depth == g.depth.max()][metric].iloc[0]),
                         max_depth=int(g.depth.max())))
    return pd.DataFrame(rows)


def test_row(hyp, family, comparison, diff, clusters=None, **extra):
    w = K.wilcoxon_paired(diff)
    lo, hi = K.bootstrap_ci(diff)
    return dict(hypothesis=hyp, family=family, comparison=comparison, n=w['n'], mean_diff=w['mean'],
                median_diff=w['median'], ci95_low=lo, ci95_high=hi, positive=w['positive'], negative=w['negative'],
                wilcoxon_p=w['p'], rank_biserial=w['rank_biserial'], dz=w['dz'], **extra)


def add_holm(rows):
    t = pd.DataFrame(rows)
    t['holm_p'] = np.nan
    for _, g in t.groupby(['hypothesis', 'family']):
        t.loc[g.index, 'holm_p'] = K.holm(g.wilcoxon_p.to_numpy())
    return t


def analyze(out):
    d = pd.read_csv(out / 'per_circuit.csv')
    c = curves_with_p0(d)
    maxp = int(d.depth.max())
    peaks = peak_table(c)
    peaks_e = peak_table(c, 'energy_quality')
    pd.concat([peaks, peaks_e]).to_csv(out / 'peak_depth.csv', index=False)

    # Summary of median curves
    curve = (c.groupby(['problem', 'scheme', 'model', 'label', 'depth'])
             [['p_quality5', 'energy_quality', 'tv_to_ideal', 'ideal_p_quality5', 'n2q', 'duration_ns']]
             .agg(['mean', 'median']).reset_index())
    curve.columns = ['_'.join(x).strip('_') if isinstance(x, tuple) else x for x in curve.columns]
    curve.to_csv(out / 'curves_summary.csv', index=False)

    pk = (peaks.groupby(['problem', 'scheme', 'model', 'label']).p_star
          .agg(['median', 'mean', lambda s: int((s == maxp).sum()), 'count']).reset_index()
          .rename(columns={'<lambda_0>': 'n_peak_at_max_depth'}))
    pk.to_csv(out / 'peak_depth_summary.csv', index=False)

    rows = []
    hi_p, mid_p = maxp, min(2, maxp)
    # H1
    for problem in ['channels', 'offloading']:
        for scheme in ['opt', 'lr']:
            g = c[(c.problem == problem) & (c.scheme == scheme) & (c.model == 'S5_full')]
            w = g.pivot_table(index='instance', columns='depth', values='p_quality5')
            if hi_p in w and mid_p in w:
                rows.append(test_row('H1', 'S5_full', f'{problem}/{scheme}: q(p={hi_p}) - q(p={mid_p})',
                                     (w[hi_p] - w[mid_p]).to_numpy(), label='[SIM-R]'))
    # H2
    for scheme in ['opt', 'lr']:
        a = peaks[(peaks.scheme == scheme) & (peaks.model == 'lam0.1')].set_index('instance').p_star
        b = peaks[(peaks.scheme == scheme) & (peaks.model == 'S5_full')].set_index('instance').p_star
        if len(a) and len(b):
            rows.append(test_row('H2', 'p_star', f'{scheme}: p*(lam0.1) - p*(S5_full)',
                                 (a - b.loc[a.index]).to_numpy(dtype=float), label='[PROJ] vs [SIM-R]'))
    # H3
    chans = ['dep2q_only', 'dep1q_only', 'amp_damp_only', 'phase_damp_only', 'relax_idle_only', 'readout_only']
    g = d[(d.scheme == 'opt') & (d.depth == hi_p)]
    loss = g.assign(loss=g.ideal_p_quality5 - g.p_quality5).pivot_table(index=['problem', 'instance'],
                                                                        columns='model', values='loss')
    for problem in ['channels', 'offloading']:
        if problem not in loss.index.get_level_values(0):
            continue
        L = loss.loc[problem]
        present = [x for x in chans if x in L]
        if not present:
            continue
        dom = 'dep2q_only' if problem == 'channels' else 'readout_only'
        for other in present:
            if other == dom or dom not in L:
                continue
            rows.append(test_row('H3', f'{problem}:{dom}', f'loss({dom}) - loss({other}) at p={hi_p} (opt)',
                                 (L[dom] - L[other]).to_numpy(), label='[SIM-R]'))
    # H4
    for scheme in ['opt', 'lr']:
        g = d[(d.scheme == scheme) & (d.depth >= 1)]
        w = g.pivot_table(index=['instance', 'depth'], columns='model', values='p_quality5')
        if 'S5_full' in w and 'S5_gate_only' in w:
            diff = (w['S5_full'] - w['S5_gate_only']).groupby(level=0).mean()
            rel = ((w['S5_full'] - w['S5_gate_only']) / w['S5_gate_only']).groupby(level=0).mean()
            rows.append(test_row('H4', 'idle', f'{scheme}: q(S5_full) - q(S5_gate_only), mean over p>=1',
                                 diff.to_numpy(), label='[SIM-R]', mean_relative_diff=float(rel.mean())))
    tests = add_holm(rows)
    tests.to_csv(out / 'tests.csv', index=False)

    # H5: fidelity proxy versus resources (descriptive)
    from scipy.stats import spearmanr
    uni = {}
    insts = {i.name: i for i in K.hardware_plan_instances()}
    fits = []
    g = d[(d.depth >= 1)].copy()
    ideal_rows = g[g.model == 'ideal'].set_index(['instance', 'scheme', 'depth'])
    # TV(ideal, uniform) needs the ideal distribution: recompute from angles
    angles = K.load(out.parent / 'angles' / 'angles.json')
    for r in angles['rows']:
        inst = insts[r['instance']]
        p = K.ideal_probs_logical(inst, r['gammas'], r['betas'])
        uni[(r['instance'], r['scheme'], r['depth'])] = float(0.5 * np.abs(p - 1 / len(p)).sum())
    g['tv_ideal_uniform'] = [uni.get((a, s, p), np.nan) for a, s, p in zip(g.instance, g.scheme, g.depth)]
    g['fidelity_proxy'] = 1 - g.tv_to_ideal / g.tv_ideal_uniform
    g.to_csv(out / 'fidelity_proxy_per_circuit.csv', index=False)
    for (model, problem), h in g[g.model != 'ideal'].groupby(['model', 'problem']):
        h = h[(h.fidelity_proxy > 0) & (h.tv_ideal_uniform > 0.05)]
        if len(h) < 5:
            continue
        logf = np.log(h.fidelity_proxy.to_numpy())
        r_n2q = spearmanr(logf, h.n2q).statistic
        r_dur = spearmanr(logf, h.duration_ns).statistic
        r_esp = spearmanr(logf, h.log_esp_lambda).statistic
        slope = np.polyfit(h.n2q.to_numpy(float), logf, 1)[0]
        X = np.c_[np.ones(len(h)), (h.n2q - h.n2q.mean()) / h.n2q.std(), (h.duration_ns - h.duration_ns.mean()) / h.duration_ns.std()]
        beta = np.linalg.lstsq(X, logf, rcond=None)[0]
        fits.append(dict(model=model, problem=problem, label=h.label.iloc[0], n_circuits=len(h),
                         spearman_logF_n2q=float(r_n2q), spearman_logF_duration=float(r_dur),
                         spearman_logF_logESP=float(r_esp), slope_logF_per_2q=float(slope),
                         effective_error_per_2q=float(1 - np.exp(slope)),
                         mean_reported_cz_error_used=float(h.mean_cz_error_used.mean()) * K.NOISE_SPECS[model].lam,
                         std_coef_n2q=float(beta[1]), std_coef_duration=float(beta[2]),
                         spearman_n2q_duration=float(spearmanr(h.n2q, h.duration_ns).statistic)))
    pd.DataFrame(fits).to_csv(out / 'gap_vs_resources_fits.csv', index=False)
    gap = d[d.depth >= 1].assign(gap=lambda x: x.ideal_p_quality5 - x.p_quality5)
    gaps = []
    for (model, problem), h in gap[gap.model != 'ideal'].groupby(['model', 'problem']):
        gaps.append(dict(model=model, problem=problem, label=h.label.iloc[0], n=len(h),
                         spearman_gap_n2q=float(spearmanr(h.gap, h.n2q).statistic),
                         spearman_gap_duration=float(spearmanr(h.gap, h.duration_ns).statistic),
                         spearman_tv_n2q=float(spearmanr(h.tv_to_ideal, h.n2q).statistic),
                         spearman_tv_duration=float(spearmanr(h.tv_to_ideal, h.duration_ns).statistic),
                         mean_gap=float(h.gap.mean())))
    pd.DataFrame(gaps).to_csv(out / 'gap_vs_resources_spearman.csv', index=False)
    print(tests.round(4).to_string())
    print(pk.to_string())
    return tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--analyze-only', action='store_true')
    args = ap.parse_args()
    mode = 'smoke' if args.smoke else 'full'
    out = K.RESULTS / mode / 'depth'
    out.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        analyze(out)
        return
    angles = K.load(K.RESULTS / mode / 'angles' / 'angles.json')
    models = SMOKE_MODELS if args.smoke else list(K.NOISE_SPECS)
    man = K.Manifest(__file__, vars(args), dict(transpiler=[9700000, 9700001, 9700002]), out,
                     extra_inputs=['noise_mitigation/preregistration.json',
                                   f'noise_mitigation/results/{mode}/angles/angles.json'])
    man.data['models'] = {m: K.NOISE_SPECS[m].__dict__ for m in models}
    man.write()
    t0 = time.time()
    d = run(out, angles, models, args.workers)
    tests = analyze(out)
    man.finish(rows=len(d), circuits=int(d.groupby(['instance', 'scheme', 'depth']).ngroups),
               wall_s=time.time() - t0, tests=len(tests))


if __name__ == '__main__':
    main()
