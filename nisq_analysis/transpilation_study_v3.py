"""v3 transpilation study and offline evaluation of calibration-aware circuit selection (C3).

Replaces the v2 strategy comparison (see results/LEIA_v2_STATUS.md: the v2 "swap networks" were
undone by ElidePermutations). Nothing is submitted to IBM.

Phase 1 (per frozen round-1 circuit with p>0, per calibration window):
  * calibration windows: S5 (W3, execution-day snapshot), S3 (W2), S1 (W1); targets come from
    swapnet.build_targets, which removes every element with calibrated error >= 0.5;
  * candidate pool (~45 compilations of the SAME logical circuit, same angles):
      preset_o{0,1,2,3}   Qiskit presets, default layout, 1/5/5/10 transpiler seeds
      o3_{trivial,dense,sabre}   preset level 3 with a forced layout method, 5 seeds each
      frac_o3             level 3 on the fractional-RZZ target, folded to [0, pi/2], 5 seeds
      swapnet_cz          TRUE odd-even swap network (explicit CX identities, no ElidePermutations)
                          on the 3 best lines of the calibration, logical order chosen to minimise CZs
      swapnet_frac_merged same network, ZZ-only positions as one native RZZ
      S0_executed         the ISA circuit actually executed in round 1 (fixed prefix, qubits 0..7)
  * metrics per candidate: two-qubit count, depth, 2q depth, duration (Target durations), log ESP
    (product of 1 - error over gates and readout), an idle-aware log ESP (ESP x prod_q exp(-idle_q/T2_q)),
    worst and mean coupler error used, mean readout error, compile time; noiseless TV to the ideal
    distribution (equivalence check, < 1e-5);
  * noisy density-matrix simulation [SIM-R] (snapshot noise model, readout applied analytically, idle
    decoherence NOT modelled) of: S0, the Qiskit default (preset_o3 seed 0), the best candidate under
    every single-metric selector, and 6 random others (correlation sample).
Phase 2:
  * multi-objective score S(C) = a*N2q + b*D2q + c*(-logESP) + d*T on per-circuit min-max normalised
    metrics; weights (simplex grid, step 0.1) fitted on DEVELOPMENT instances under S5 only, then
    frozen and evaluated on TEST instances and on the held-out calibrations S3 and S1;
  * stale-versus-fresh calibration: the ESP-selected circuit chosen with S1 (or S3) is evaluated under
    the S5 noise model and compared with the circuit selected with S5 itself ("layout fixo x atualizado").
Outputs in results/v3/: transpilation_v3_candidates.csv, transpilation_v3_selection.csv,
transpilation_v3_stale.csv, transpilation_v3_mo_weights.json, manifest_transpilation_v3.json.
Resumable (checkpoint jsonl per phase).
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from qiskit import qpy
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

import common as C
import swapnet as SN
from transpilation_study import TargetBackend, absorb_global_phase_gates, fold_fractional, ideal_probs, noisy_probs

sys.path.insert(0, str(C.REPO / 'effectiveness_study'))
from hardware import H, ch, decode, feasibility_mask, load, qa  # noqa: E402

SNAPS = ['S5', 'S3', 'S1']          # one snapshot per distinct calibration window (W3, W2, W1)
SEED = 9600000
OUT = C.OUT / 'v3'
CK1 = OUT / 'transpilation_v3_phase1.jsonl'
CK2 = OUT / 'transpilation_v3_phase2.jsonl'
N_RANDOM = 6
SELECTORS = {  # name -> (column, direction)
    'sel_esp': ('log_esp', 'max'),
    'sel_idle_esp': ('log_esp_idle', 'max'),
    'sel_min_2q': ('two_qubit', 'min'),
    'sel_min_depth2q': ('depth_2q', 'min'),
    'sel_min_duration': ('duration_us', 'min'),
}
MO_FEATURES = ['two_qubit', 'depth_2q', 'neg_log_esp', 'duration_us']
DEFAULT = 'preset_o3_s0'
STATE = {}


# ------------------------------------------------------------------------------------------------
def setup():
    S = {}
    for snap in SNAPS:
        tg, frac, cal, dead = SN.build_targets(snap)
        S[snap] = dict(target=tg, frac=frac, cal=cal, dead=dead,
                       noise=NoiseModel.from_backend(TargetBackend(tg)),
                       noise_frac=NoiseModel.from_backend(TargetBackend(frac)),
                       lines={n: SN.enumerate_lines(tg, n) for n in (6, 8)},
                       # fractional networks need native RZZ on every line edge: some couplers have a
                       # working CZ but an inoperable RZZ (e.g. 95-99, 99-115 in S5)
                       lines_frac={n: SN.enumerate_lines(frac, n, kind='rzz') for n in (6, 8)})
    STATE.update(S=S, sim=AerSimulator(method='density_matrix', max_parallel_threads=1),
                 plan=load(H / 'plan.json'), order=load(H / 'round1/order.json'),
                 executed=C.load_campaign_circuits('expanded_round1'))


def circuit_case(pub):
    r = STATE['plan'][STATE['order'][pub]]
    m = decode(r)
    e = ch.all_energies(m)
    valid = feasibility_mask(r['payload']) if r['problem'] == 'offloading' else np.ones(len(e), bool)
    reference = float(e[valid].min())
    ideal = np.abs(qa.state(m, r['gammas'], r['betas'], energies=e, start=r['start'])) ** 2
    logical = qa.circuit(m, r['gammas'], r['betas'], r['start'], measure=True)
    return r, m, e, valid, reference, ideal, logical


def candidate_thunks(pub, snap):
    """Ordered dict name -> (family, thunk). Deterministic: the same name always compiles the same circuit."""
    r, m, *_ , logical = circuit_case(pub)
    S = STATE['S'][snap]
    tg, frac = S['target'], S['frac']
    n, depth = m.qubits, r['depth']
    th = {'S0_executed': ('S0_executed', lambda: STATE['executed'][pub])}

    def pm(t, level, seed, layout_method=None):
        return generate_preset_pass_manager(target=t, optimization_level=level, seed_transpiler=seed,
                                            layout_method=layout_method)
    for level, seeds in [(0, 1), (1, 5), (2, 5), (3, 10)]:
        for s in range(seeds):
            th[f'preset_o{level}_s{s}'] = (f'preset_o{level}', lambda L=level, s=s: pm(tg, L, SEED + s).run(logical))
    for lm in ('trivial', 'dense', 'sabre'):
        for s in range(5):
            th[f'o3_{lm}_s{s}'] = (f'o3_{lm}', lambda lm=lm, s=s: pm(tg, 3, SEED + s, lm).run(logical))
    for s in range(5):
        th[f'frac_o3_s{s}'] = ('frac_o3', lambda s=s: absorb_global_phase_gates(
            fold_fractional(pm(frac, 3, SEED + s).run(logical), frac)))
    order, _ = SN.best_order(m, depth)
    info = SN.network_cost(m, depth, order)
    for mode, t_rank, pool in (('cz', tg, S['lines'][n]), ('frac_merged', frac, S['lines_frac'][n])):
        for k, (_, line) in enumerate(SN.rank_lines(t_rank, pool, info, mode=mode, top=3)):
            th[f'swapnet_{mode}_line{k}'] = (f'swapnet_{mode}', lambda line=line, mode=mode: absorb_global_phase_gates(
                SN.compile_network(m, r['gammas'], r['betas'], r['start'], line, tg, frac, mode=mode, order=order)[0]))
    return th


def candidate_metrics(isa, snap, is_frac):
    S = STATE['S'][snap]
    t = S['frac'] if is_frac else S['target']
    cal = S['cal']
    phys = C.measured_physical_qubits(isa)
    log_esp, errs_2q, busy, unknown = 0.0, [], defaultdict(float), 0
    for inst in isa.data:
        name = inst.operation.name
        if name in ('barrier', 'measure'):
            continue
        q = tuple(isa.find_bit(x).index for x in inst.qubits)
        props = t[name].get(q) if name in t.operation_names else None
        if props is None:
            unknown += 1
            continue
        err = props.error or 0.0
        log_esp += np.log1p(-err)
        for x in q:
            busy[x] += props.duration or 0.0
        if len(q) == 2:
            errs_2q.append(err)
    ro = [t['measure'][(p,)].error for p in phys]
    log_esp += float(np.sum(np.log1p(-np.array(ro))))
    body = isa.remove_final_measurements(inplace=False)
    duration = float(body.estimate_duration(t, unit='s'))
    active = sorted(busy)
    t2 = np.array([cal.t2[q] for q in active]) * 1e-6
    idle = np.array([max(duration - busy[q], 0.0) for q in active])
    log_idle = float(-(idle / t2).sum()) if len(active) else 0.0
    names = [inst.operation.name for inst in isa.data if len(inst.qubits) == 2 and inst.operation.name != 'barrier']
    one_q = sum(1 for inst in isa.data if len(inst.qubits) == 1 and inst.operation.name not in ('measure', 'barrier'))
    return dict(physical=' '.join(map(str, phys)), active_qubits=len(active), unknown_ops=unknown,
                two_qubit=len(names), cz=names.count('cz'), rzz=names.count('rzz'), one_qubit=one_q,
                depth=body.depth(lambda x: x.operation.name != 'barrier'),
                depth_2q=body.depth(lambda x: len(x.qubits) == 2 and x.operation.name != 'barrier'),
                duration_us=duration * 1e6, log_esp=log_esp, log_esp_idle=log_esp + log_idle,
                worst_2q_error=float(max(errs_2q)) if errs_2q else 0.0,
                mean_2q_error=float(np.mean(errs_2q)) if errs_2q else 0.0,
                mean_readout_error=float(np.mean(ro)),
                uses_inoperable=SN.circuit_uses_inoperable(isa, S['dead']))


def quality(isa, snap, is_frac, case):
    r, m, e, valid, reference, ideal, _ = case
    S = STATE['S'][snap]
    phys = C.measured_physical_qubits(isa)
    p = noisy_probs(isa, phys, S['noise_frac'] if is_frac else S['noise'], S['cal'], STATE['sim'])
    good = valid & (e <= reference * 1.05 + 1e-7)
    opt = valid & (e <= reference + 1e-7)
    return dict(sim_tv_to_ideal=float(0.5 * np.abs(p - ideal).sum()), sim_p_quality5=float(p[good].sum()),
                sim_p_optimal=float(p[opt].sum()), ideal_p_quality5=float(ideal[good].sum()))


def is_frac_name(name):
    return name.startswith('frac_') or name.startswith('swapnet_frac')


def phase1(task):
    pub, snap = task
    t0 = time.time()
    case = circuit_case(pub)
    r, ideal = case[0], case[5]
    rows, compiled = [], {}
    for name, (family, thunk) in candidate_thunks(pub, snap).items():
        t = time.perf_counter()
        try:
            isa = thunk()
        except Exception as ex:  # recorded, never silently dropped
            rows.append(dict(pub=pub, snapshot=snap, candidate=name, family=family, error=repr(ex)[:300]))
            continue
        secs = time.perf_counter() - t if name != 'S0_executed' else float('nan')
        tv = SN.noiseless_tv(isa, ideal)
        assert tv < 1e-5, f'{name} not equivalent for {r["id"]} ({snap}): TV {tv}'
        row = dict(pub=pub, snapshot=snap, candidate=name, family=family, compile_s=secs, tv_noiseless=tv,
                   **candidate_metrics(isa, snap, is_frac_name(name)))
        rows.append(row)
        compiled[name] = isa
    ok = pd.DataFrame([x for x in rows if 'error' not in x and not x['uses_inoperable']])
    pick = {'S0_executed', DEFAULT}
    for col, how in SELECTORS.values():
        gg = ok.sort_values([col, 'log_esp'], ascending=[True, False]) if how == 'min' \
            else ok.sort_values([col, 'two_qubit'], ascending=[False, True])
        pick.add(gg.iloc[0].candidate)
    rng = np.random.default_rng(SEED + 1000 * pub + SNAPS.index(snap))
    rest = sorted(set(ok.candidate) - pick)
    pick |= set(rng.choice(rest, size=min(N_RANDOM, len(rest)), replace=False).tolist())
    for row in rows:
        if row.get('candidate') in pick and 'error' not in row and not row['uses_inoperable']:
            row.update(quality(compiled[row['candidate']], snap, is_frac_name(row['candidate']), case))
            row['simulated'] = True
    meta = dict(id=r['id'], instance=r['instance'], problem=r['problem'], ansatz=r['ansatz'], depth=r['depth'],
                qubits=case[1].qubits)
    for row in rows:
        row.update(meta)
    return task, rows, f'{r["id"]} {snap}: {len(rows)} candidates, {len(pick)} simulated, {time.time() - t0:.0f}s'


# ------------------------------------------------------------------------------------------------
def minmax(g, col):
    lo, hi = g[col].min(), g[col].max()
    return (g[col] - lo) / (hi - lo) if hi > lo else g[col] * 0.0


def mo_scores(df, w):
    out = []
    for _, g in df.groupby(['pub', 'snapshot']):
        g = g.copy()
        s = sum(w[k] * minmax(g, f) for k, f in enumerate(MO_FEATURES))
        out.append(s)
    return pd.concat(out).reindex(df.index)


def split_instances(df):
    inst = sorted(df.instance.unique())
    dev = set(inst[0::2])
    return dev, set(inst) - dev


def fit_weights(df):
    """Simplex grid (step 0.1); objective: mean within-circuit Spearman(S, simulated TV) on DEV x S5 rows."""
    dev, _ = split_instances(df)
    d = df[df.instance.isin(dev) & (df.snapshot == 'S5') & df.simulated.fillna(False)].copy()
    best, best_val, table = None, -np.inf, []
    grid = [x / 10 for x in range(11)]
    for a in grid:
        for b in grid:
            for c in grid:
                dd = round(1 - a - b - c, 10)
                if dd < -1e-9:
                    continue
                w = (a, b, c, max(dd, 0.0))
                s = mo_scores(d, w)
                rhos = []
                for _, g in d.assign(S=s).groupby(['pub', 'snapshot']):
                    if len(g) >= 4 and g.S.nunique() > 1 and g.sim_tv_to_ideal.nunique() > 1:
                        rhos.append(g[['S', 'sim_tv_to_ideal']].corr(method='spearman').iloc[0, 1])
                val = float(np.mean(rhos)) if rhos else -np.inf
                table.append(dict(w=w, mean_rho=val, circuits=len(rhos)))
                if val > best_val + 1e-12:
                    best, best_val = w, val
    return best, best_val, table


def phase2(task):
    """Simulate the MO-selected candidate (if needed) and the stale-calibration cases for one (pub, snapshot)."""
    pub, snap, need_mo, stale_from = task
    stale_from = [tuple(x) for x in stale_from]
    case = circuit_case(pub)
    out = []
    for name, src in ([(need_mo, snap)] if need_mo else []) + [(nm, s) for s, nm in stale_from]:
        family, thunk = candidate_thunks(pub, src)[name]
        isa = thunk()
        q = quality(isa, snap, is_frac_name(name), case)
        out.append(dict(pub=pub, eval_snapshot=snap, chosen_on=src, candidate=name, **q))
    return task, out


def run_pool(tasks, fn, ck, workers, label):
    """Resumable process pool; tasks are JSON-serialisable and keyed by their JSON text."""
    key = lambda t: json.dumps(t)  # noqa: E731
    done = {}
    if ck.exists():
        for line in ck.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            done[key(item['task'])] = item['rows']
    todo = [t for t in tasks if key(list(t) if isinstance(t, tuple) else t) not in done]
    print(f'{label}: {len(done)} from checkpoint, {len(todo)} to run, {workers} workers', flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=setup) as pool:
        for k, res in enumerate(pool.map(fn, todo), 1):
            task = json.loads(json.dumps(res[0]))
            done[key(task)] = res[1]
            with ck.open('a', encoding='utf-8') as f:
                f.write(json.dumps({'task': task, 'rows': res[1]}, default=float) + '\n')
            msg = res[2] if len(res) > 2 else ''
            print(f'[{label} {k}/{len(todo)}] {msg} total {time.time() - started:.0f}s', flush=True)
    return {k: v for k, v in done.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='2 circuits x S5 only, written under results/v3/smoke')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    global OUT, CK1, CK2
    if args.smoke:
        OUT = C.OUT / 'v3' / 'smoke'
        CK1, CK2 = OUT / 'phase1.jsonl', OUT / 'phase2.jsonl'
    OUT.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    plan, order = load(H / 'plan.json'), load(H / 'round1/order.json')
    pubs = [i for i in range(len(order)) if plan[order[i]]['depth'] > 0]
    snaps = SNAPS
    if args.smoke:
        pubs, snaps = [pubs[0], pubs[-1]], ['S5']
    tasks1 = [(p, s) for p in pubs for s in snaps]
    done1 = run_pool(tasks1, phase1, CK1, args.workers, 'phase1')
    cand = pd.DataFrame([row for t in tasks1 for row in done1[json.dumps(list(t))]])
    if 'error' not in cand:
        cand['error'] = np.nan
    cand['simulated'] = cand.get('simulated', pd.Series(False, index=cand.index)).fillna(False).astype(bool)
    cand['neg_log_esp'] = -cand['log_esp']
    cand.to_csv(OUT / 'transpilation_v3_candidates.csv', index=False)
    valid = cand[cand.error.isna() & ~cand.uses_inoperable.fillna(False).astype(bool)].copy()

    # ---- phase 2: multi-objective weights (DEV x S5), selections, stale calibrations -------------
    w, rho, table = fit_weights(valid)
    dev, test = split_instances(valid)
    json.dump(dict(weights=dict(zip(MO_FEATURES, w)), dev_mean_spearman=rho, dev_instances=sorted(dev),
                   test_instances=sorted(test), grid=table, features_normalisation='per-circuit min-max over the pool'),
              open(OUT / 'transpilation_v3_mo_weights.json', 'w'), indent=1, default=float)
    valid['mo_score'] = mo_scores(valid, w)
    picks = []
    for (pub, snap), g in valid.groupby(['pub', 'snapshot']):
        sel = {'S0_executed': 'S0_executed', 'qiskit_default_o3': DEFAULT}
        for name, (col, how) in SELECTORS.items():
            gg = g.sort_values([col, 'log_esp'], ascending=[True, False]) if how == 'min' else g.sort_values([col, 'two_qubit'], ascending=[False, True])
            sel[name] = gg.iloc[0].candidate
        sel['sel_multiobjective'] = g.sort_values(['mo_score', 'log_esp'], ascending=[True, False]).iloc[0].candidate
        for k, v in sel.items():
            picks.append(dict(pub=pub, snapshot=snap, selector=k, candidate=v))
    picks = pd.DataFrame(picks)
    simulated = set(map(tuple, valid[valid.simulated][['pub', 'snapshot', 'candidate']].values.tolist()))
    tasks2 = []
    if not args.smoke:
        esp_pick = picks[picks.selector == 'sel_esp'].set_index(['pub', 'snapshot']).candidate
    for (pub, snap), g in picks.groupby(['pub', 'snapshot']):
        mo = g[g.selector == 'sel_multiobjective'].candidate.item()
        need = mo if (pub, snap, mo) not in simulated else None
        stale = []
        if snap == 'S5' and not args.smoke:
            stale = [(s, esp_pick.loc[(pub, s)]) for s in ('S3', 'S1') if (pub, s) in esp_pick.index]
        if need or stale:
            tasks2.append([int(pub), snap, need, [list(x) for x in stale]])
    done2 = run_pool(tasks2, phase2, CK2, args.workers, 'phase2') if tasks2 else {}
    extra = pd.DataFrame([row for rows in done2.values() for row in rows])
    qcols = ['sim_tv_to_ideal', 'sim_p_quality5', 'sim_p_optimal', 'ideal_p_quality5']
    qual = valid[valid.simulated][['pub', 'snapshot', 'candidate'] + qcols]
    if len(extra):
        same = extra[extra.chosen_on == extra.eval_snapshot].rename(columns={'eval_snapshot': 'snapshot'})
        qual = pd.concat([qual, same[['pub', 'snapshot', 'candidate'] + qcols]]).drop_duplicates(['pub', 'snapshot', 'candidate'])
        stale = extra[extra.chosen_on != extra.eval_snapshot]
        fresh = picks[(picks.selector == 'sel_esp') & (picks.snapshot == 'S5')].merge(
            qual, on=['pub', 'snapshot', 'candidate'])
        stale = stale.merge(fresh[['pub', 'candidate'] + qcols].rename(columns={c: f'fresh_{c}' for c in qcols + ['candidate']}),
                            on='pub', how='left')
        stale.to_csv(OUT / 'transpilation_v3_stale.csv', index=False)
    meta = valid[['pub', 'snapshot', 'candidate', 'family', 'two_qubit', 'depth_2q', 'duration_us', 'log_esp',
                  'log_esp_idle', 'worst_2q_error', 'physical', 'id', 'instance', 'problem', 'ansatz', 'depth']]
    sel = picks.merge(meta, on=['pub', 'snapshot', 'candidate'], how='left').merge(qual, on=['pub', 'snapshot', 'candidate'], how='left')
    sel['split'] = np.where(sel.instance.isin(dev), 'dev', 'test')
    sel.to_csv(OUT / 'transpilation_v3_selection.csv', index=False)
    src = {f: hashlib.sha256((C.HERE / f).read_bytes()).hexdigest() for f in
           ['transpilation_study_v3.py', 'swapnet.py', 'transpilation_study.py', 'common.py']}
    import qiskit, qiskit_aer
    json.dump(dict(script='transpilation_study_v3.py', args=vars(args), started_utc=started.isoformat(),
                   finished_utc=datetime.now(timezone.utc).isoformat(), source_sha256=src, snapshots=snaps,
                   circuits=len(pubs), candidates_rows=len(cand), seeds=dict(transpiler=SEED, random_sample=f'{SEED}+1000*pub+snap'),
                   versions=dict(qiskit=qiskit.__version__, qiskit_aer=qiskit_aer.__version__, python=platform.python_version()),
                   cpu_count=__import__('os').cpu_count(), workers=args.workers,
                   note='[COMP] metrics + [SIM-R] density-matrix simulation without idle decoherence; no hardware'),
              open(OUT / 'manifest_transpilation_v3.json', 'w'), indent=1)
    print('done', len(cand), 'candidate rows;', len(sel), 'selections')


if __name__ == '__main__':
    main()
