"""T19: zero-noise extrapolation for ENERGY ESTIMATION only (Estimator-style) [SIM-R].

Circuits: ideal-sim optimized angles (angles.py), p in {1,2,3}, 20 SBRC hardware-plan
instances, compiled noise-aware on the S5 Target without inoperable elements.
Noise amplification: local CZ folding (each CZ -> CZ^lambda, lambda in {1,3,5,7}); the folded
circuit is re-scheduled ALAP, so idle relaxation grows with the longer schedule. 1q gates and
readout are NOT amplified (so the extrapolation targets the 2q-noise-free limit).
Noise: S5_full (gate depolarizing complement + thermal relaxation, idle relaxation, readout).
Shot noise: 4096 shots per factor, R repetitions of the whole experiment drawn from the exact
noisy distributions; readout handled (a) not at all ('raw') or (b) by exact tensored inversion
with the (known) simulated confusion ('rem', an upper bound on REM quality).
Extrapolators: linear (least squares), Richardson (Lagrange through all points), exp_asym
(log-linear with the fully-mixed asymptote fixed), exp_free (3-parameter exponential).
Cost: shots multiplier = number of factors; QPU-time multiplier ~ sum of schedule durations.
A separate block shows that ZNE gives no better SAMPLES of good solutions.

Usage: python zne_energy.py [--smoke] [--workers 4] [--reps 500]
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

FACTORS = [1, 3, 5, 7]
FACTOR_SETS = {'135': [1, 3, 5], '1357': [1, 3, 5, 7]}
SHOTS = 4096
SPEC = K.NoiseSpec('zne_S5_full_noreadout', 'complement', 'complement', 'thermal', 'thermal', False)
SEED = 9720000
STATE = {}


def setup():
    STATE['dev'] = K.Device('S5')
    STATE['builder'] = K.NoiseBuilder(STATE['dev'])
    STATE['insts'] = {i.name: i for i in K.hardware_plan_instances()}


def fold_cz(isa, factor):
    out = isa.copy_empty_like()
    for inst in isa.data:
        if inst.operation.name == 'cz':
            for _ in range(factor):
                out.append(inst)
        else:
            out.append(inst)
    return out


def process(task):
    t0 = time.time()
    dev, b = STATE['dev'], STATE['builder']
    inst = STATE['insts'][task['instance']]
    g, bt = task['gammas'], task['betas']
    isa = K.compile_noise_aware(K.qa.circuit(inst.model, g, bt, None, measure=True), dev)
    ideal = K.ideal_probs_logical(inst, g, bt)
    pre, post, dur, n2q = {}, {}, {}, {}
    readout_spec = K.NoiseSpec('ro', readout=True)
    for f in FACTORS:
        fol = fold_cz(isa, f)
        cp = K.compact(K.schedule(fol, dev), dev, scheduled=True)
        tv = 0.5 * np.abs(K.ideal_probs_compact(cp) - ideal).sum()
        assert tv < 1e-5, f'folded circuit not equivalent: {tv}'
        p = K.simulate(cp, SPEC, b)
        pre[f] = p.tolist()
        post[f] = b.readout_forward(p, cp, readout_spec).tolist()
        dur[f] = K.duration_ns(cp, dev)
        n2q[f] = K.two_qubit_count(fol)
    cp1 = K.compact(isa)
    confusion = [[float(dev.p01[cp1.phys[s]]), float(dev.p10[cp1.phys[s]])] for s in cp1.measured]
    return dict(key=task['key'], instance=inst.name, problem=inst.problem, depth=task['depth'],
                ideal=ideal.tolist(), pre=pre, post=post, duration_ns=dur, n2q=n2q, confusion=confusion,
                seconds=time.time() - t0)


# ---------------------------------------------------------------------------------------
def inverse_energy_vector(e, confusion):
    """e_rem such that counts @ e_rem / N equals the energy of the tensored-inverse quasi-distribution."""
    n = len(confusion)
    t = np.asarray(e, float).reshape((2,) * n)
    for k, (p01, p10) in enumerate(confusion):
        a = np.array([[1 - p01, p10], [p01, 1 - p10]])
        ainv_t = np.linalg.inv(a).T
        t = np.moveaxis(np.tensordot(ainv_t, t, axes=([1], [n - 1 - k])), 0, n - 1 - k)
    return t.reshape(-1)


def richardson_weights(x):
    x = np.asarray(x, float)
    w = np.ones(len(x))
    for i in range(len(x)):
        for j in range(len(x)):
            if i != j:
                w[i] *= x[j] / (x[j] - x[i])
    return w


def extrapolate(x, Y, method, asym=None):
    """Y: (R, k) estimates at scale factors x -> (R,) zero-noise estimates (NaN where undefined)."""
    x = np.asarray(x, float)
    if method == 'none':
        return Y[:, 0]
    if method == 'linear':
        A = np.c_[np.ones(len(x)), x]
        coef = np.linalg.lstsq(A, Y.T, rcond=None)[0]
        return coef[0]
    if method == 'richardson':
        return Y @ richardson_weights(x)
    if method == 'exp_asym':
        Z = Y - asym
        sign = np.sign(Z[:, :1])
        ok = np.all(Z * sign > 0, axis=1)
        L = np.log(np.where(ok[:, None], Z * sign, 1.0))
        A = np.c_[np.ones(len(x)), x]
        coef = np.linalg.lstsq(A, L.T, rcond=None)[0]
        est = asym + sign[:, 0] * np.exp(coef[0])
        return np.where(ok, est, np.nan)
    if method == 'exp_free':
        # three equally spaced points (1,3,5): closed form for a + b*s^x, valid when 0 < q < 1
        i1, i3, i5 = [list(x).index(v) for v in (1, 3, 5)]
        d1 = Y[:, i3] - Y[:, i1]
        d2 = Y[:, i5] - Y[:, i3]
        with np.errstate(divide='ignore', invalid='ignore'):
            q = d2 / d1
            s = np.sqrt(q)
            est = Y[:, i1] - d1 / (s * (1 + s))
        return np.where((q > 0) & (q < 1), est, np.nan)
    raise ValueError(method)


METHODS = ['none', 'linear', 'richardson', 'exp_asym', 'exp_free']


def analyze_circuit(c, inst, reps, rng, boot_reps=50, B=200):
    e = inst.energies
    span = inst.uniform_energy - inst.reference
    E_ideal = float(np.dot(c['ideal'], e))
    e_rem = inverse_energy_vector(e, c['confusion'])
    rows, cover = [], []
    samples = {}
    for f in FACTORS:
        samples[f] = rng.multinomial(SHOTS, np.asarray(c['post'][f]) / np.sum(c['post'][f]), size=reps)
    for readout in ['rem', 'raw']:
        ev = e_rem if readout == 'rem' else np.asarray(e, float)
        Y = np.stack([samples[f] @ ev / SHOTS for f in FACTORS], axis=1)  # (reps, 4)
        exact = np.array([np.dot(c['pre' if readout == 'rem' else 'post'][f], e) for f in FACTORS])
        # asymptote of complete depolarization (before readout for 'rem'; readout-applied for 'raw')
        if readout == 'rem':
            asym = float(np.mean(e))
        else:
            u = np.full(len(e), 1 / len(e))
            asym = float(_readout_apply(u, c['confusion']) @ e)
        for fs_name, fs in FACTOR_SETS.items():
            idx = [FACTORS.index(v) for v in fs]
            for method in METHODS:
                if method == 'exp_free' and fs_name != '135':
                    continue
                if method == 'none' and fs_name != '135':
                    continue
                est = extrapolate(fs, Y[:, idx], method, asym)
                ex = extrapolate(fs, exact[idx][None, :], method, asym)[0]
                ok = np.isfinite(est)
                err = (est[ok] - E_ideal) / span
                k = 1 if method == 'none' else len(fs)
                rows.append(dict(instance=inst.name, problem=inst.problem, depth=c['depth'], readout=readout,
                                 factors=fs_name if method != 'none' else '1', method=method,
                                 shots_per_factor=SHOTS, total_shots=k * SHOTS, reps=reps,
                                 valid_fraction=float(ok.mean()),
                                 exact_limit_error=float((ex - E_ideal) / span) if np.isfinite(ex) else np.nan,
                                 bias=float(err.mean()) if ok.any() else np.nan,
                                 sd=float(err.std(ddof=1)) if ok.sum() > 1 else np.nan,
                                 rmse=float(np.sqrt(np.mean(err ** 2))) if ok.any() else np.nan,
                                 mae=float(np.mean(np.abs(err))) if ok.any() else np.nan,
                                 time_multiplier=float(sum(c['duration_ns'][f] for f in fs) / c['duration_ns'][1])
                                 if method != 'none' else 1.0,
                                 n2q_factor1=c['n2q'][1], label='[SIM-R]'))
                # bootstrap CI coverage of the ideal energy from single experiments
                if method in ('none', 'richardson', 'linear') and readout == 'rem':
                    hits = []
                    for r in range(min(boot_reps, reps)):
                        bs = np.stack([rng.multinomial(SHOTS, samples[f][r] / SHOTS, size=B) @ ev / SHOTS
                                       for f in fs], axis=1)
                        be = extrapolate(fs, bs, method, asym)
                        lo, hi = np.nanquantile(be, [0.025, 0.975])
                        hits.append(lo <= E_ideal <= hi)
                    cover.append(dict(instance=inst.name, problem=inst.problem, depth=c['depth'], method=method,
                                      factors=fs_name if method != 'none' else '1', readout=readout,
                                      ci_coverage_of_ideal=float(np.mean(hits)), experiments=len(hits), boot=B))
    # sampling of good solutions: per-shot probability at each factor (post-readout, what is sampled)
    good = inst.good_mask()
    q = {f: float(np.sum(np.asarray(c['post'][f])[good])) for f in FACTORS}
    samp = []
    for N in [4, 16, 64, 256]:
        for fs_name, fs in FACTOR_SETS.items():
            k = len(fs)
            only1 = 1 - (1 - q[1]) ** (k * N)
            zne_alloc = 1 - np.prod([(1 - q[f]) ** N for f in fs])
            rich_q = float(np.dot([q[f] for f in fs], richardson_weights(fs)))
            samp.append(dict(instance=inst.name, problem=inst.problem, depth=c['depth'], shots_per_factor=N,
                             factors=fs_name, q_factor1=q[1], q_factor3=q[3], q_factor5=q[5], q_factor7=q[7],
                             p_success_all_at_factor1=only1, p_success_zne_allocation=zne_alloc,
                             factor1_at_least_as_good=bool(only1 >= zne_alloc - 1e-15),
                             richardson_extrapolated_q=rich_q, ideal_q=float(np.sum(np.asarray(c['ideal'])[good])),
                             label='[SIM-R]; extrapolated q is an estimate, not a sample'))
    return rows, cover, samp


def _readout_apply(p, confusion):
    n = len(confusion)
    t = np.asarray(p, float).reshape((2,) * n)
    for k, (p01, p10) in enumerate(confusion):
        a = np.array([[1 - p01, p10], [p01, 1 - p10]])
        t = np.moveaxis(np.tensordot(a, t, axes=([1], [n - 1 - k])), 0, n - 1 - k)
    return t.reshape(-1)


def analyze(out, reps):
    raw = [json.loads(line) for line in (out / 'checkpoint.jsonl').read_text(encoding='utf-8').splitlines()]
    insts = {i.name: i for i in K.hardware_plan_instances()}
    rng = np.random.default_rng(SEED)
    rows, cover, samp = [], [], []
    for c in sorted(raw, key=lambda x: x['key']):
        c['pre'] = {int(k): v for k, v in c['pre'].items()}
        c['post'] = {int(k): v for k, v in c['post'].items()}
        c['duration_ns'] = {int(k): v for k, v in c['duration_ns'].items()}
        c['n2q'] = {int(k): v for k, v in c['n2q'].items()}
        r, cv, s = analyze_circuit(c, insts[c['instance']], reps, rng)
        rows += r
        cover += cv
        samp += s
    d = pd.DataFrame(rows)
    d.to_csv(out / 'zne_per_circuit.csv', index=False)
    pd.DataFrame(cover).to_csv(out / 'zne_bootstrap_coverage.csv', index=False)
    s = pd.DataFrame(samp)
    s.to_csv(out / 'zne_sampling_vs_estimation.csv', index=False)
    # variance amplification and cost relative to unmitigated (same readout handling)
    base = d[d.method == 'none'].set_index(['instance', 'depth', 'readout'])
    d['var_ratio'] = [r.sd ** 2 / base.loc[(r.instance, r.depth, r.readout)].sd ** 2 for r in d.itertuples()]
    d['shots_to_match_se_multiplier'] = d.var_ratio * d.total_shots / SHOTS
    d.to_csv(out / 'zne_per_circuit.csv', index=False)
    summ = (d.groupby(['problem', 'depth', 'readout', 'factors', 'method'])
            [['bias', 'sd', 'rmse', 'exact_limit_error', 'valid_fraction', 'var_ratio', 'time_multiplier',
              'shots_to_match_se_multiplier']].mean().reset_index())
    summ.to_csv(out / 'zne_summary.csv', index=False)
    # H8: per instance, RMSE averaged over p >= 2 (fallback: all depths in smoke), rem readout
    tests = []
    dd = d[(d.readout == 'rem')]
    dd2 = dd[dd.depth >= 2] if (dd.depth >= 2).any() else dd
    piv = dd2.groupby(['instance', 'method', 'factors']).rmse.mean().unstack(['method', 'factors'])
    for fs in ['135', '1357']:
        for m in ['linear', 'richardson', 'exp_asym']:
            if (m, fs) in piv:
                diff = (piv[(m, fs)] - piv[('none', '1')]).to_numpy()
                w = K.wilcoxon_paired(diff)
                lo, hi = K.bootstrap_ci(diff)
                tests.append(dict(hypothesis='H8', family='primary', comparison=f'RMSE({m},{fs}) - RMSE(unmitigated)',
                                  depths='>=2', n=w['n'], mean_diff=w['mean'], ci95_low=lo, ci95_high=hi,
                                  zne_better=w['negative'], zne_worse=w['positive'], wilcoxon_p=w['p'],
                                  rank_biserial=w['rank_biserial'], dz=w['dz'], label='[SIM-R]'))
    if ('exp_free', '135') in piv:
        diff = (piv[('exp_free', '135')] - piv[('none', '1')]).dropna().to_numpy()
        w = K.wilcoxon_paired(diff)
        lo, hi = K.bootstrap_ci(diff)
        tests.append(dict(hypothesis='H8', family='secondary', comparison='RMSE(exp_free,135) - RMSE(unmitigated)',
                          depths='>=2', n=w['n'], mean_diff=w['mean'], ci95_low=lo, ci95_high=hi,
                          zne_better=w['negative'], zne_worse=w['positive'], wilcoxon_p=w['p'],
                          rank_biserial=w['rank_biserial'], dz=w['dz'], label='[SIM-R]'))
    t = pd.DataFrame(tests)
    if len(t):
        t['holm_p'] = np.nan
        for _, g in t.groupby('family'):
            t.loc[g.index, 'holm_p'] = K.holm(g.wilcoxon_p.to_numpy())
    # H9
    h9 = dict(hypothesis='H9', cells=int(len(s)), factor1_at_least_as_good=int(s.factor1_at_least_as_good.sum()),
              richardson_q_above_q1=int((s.richardson_extrapolated_q > s.q_factor1 + 1e-12).sum()))
    t.to_csv(out / 'zne_tests.csv', index=False)
    K.json_dump(out / 'zne_h9.json', h9)
    print(summ[(summ.readout == 'rem')].round(4).to_string())
    print(t.round(4).to_string())
    print(h9)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--reps', type=int, default=500)
    ap.add_argument('--analyze-only', action='store_true')
    args = ap.parse_args()
    mode = 'smoke' if args.smoke else 'full'
    out = K.RESULTS / mode / 'zne'
    out.mkdir(parents=True, exist_ok=True)
    reps = 60 if args.smoke else args.reps
    if args.analyze_only:
        analyze(out, reps)
        return
    angles = K.load(K.RESULTS / mode / 'angles' / 'angles.json')
    depths = [1] if args.smoke else [1, 2, 3]
    tasks = [dict(key=f"{r['instance']}|{r['depth']}", instance=r['instance'], depth=r['depth'],
                  gammas=r['gammas'], betas=r['betas'])
             for r in angles['rows'] if r['scheme'] == 'opt' and r['depth'] in depths]
    man = K.Manifest(__file__, vars(args), dict(sampling=SEED, transpiler=[9700000, 9700001, 9700002]), out,
                     extra_inputs=['noise_mitigation/preregistration.json',
                                   f'noise_mitigation/results/{mode}/angles/angles.json'])
    ck = out / 'checkpoint.jsonl'
    done = set()
    if ck.exists():
        done = {json.loads(line)['key'] for line in ck.read_text(encoding='utf-8').splitlines()}
    todo = [t for t in tasks if t['key'] not in done]
    todo.sort(key=lambda t: (-t['depth'], t['instance'].startswith('offloading')))
    t0 = time.time()
    print(f'{len(done)} done, {len(todo)} to run', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup) as pool:
        for k, c in enumerate(pool.map(process, todo), 1):
            with ck.open('a', encoding='utf-8') as f:
                f.write(json.dumps(c) + '\n')
            print(f'[{k}/{len(todo)}] {c["key"]} {c["seconds"]:.1f}s total {time.time() - t0:.0f}s', flush=True)
    t = analyze(out, reps)
    man.finish(circuits=len(tasks), reps=reps, shots_per_factor=SHOTS, wall_s=time.time() - t0, tests=len(t))


if __name__ == '__main__':
    main()
