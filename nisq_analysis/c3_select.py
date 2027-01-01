"""C3 on-line selection for E2: the SAME candidate pool and the SAME frozen rule as transpilation_study_v3,
applied to the calibration of the execution day. This module never submits anything.

Kept separate from transpilation_study_v3.py so that the offline study's source (hashed in its manifest) is
not modified while/after it runs. It reuses that module's candidate generator and metrics unchanged:

    day = day_state(calibration)                 # build_targets on the day's properties (dead elements removed)
    isa, info = select(plan_index, day, frozen)  # frozen = json of results/v3/frozen_selector.json
    bad = isa_violations(isa, backend.target)    # every instruction must exist on the live backend

frozen_selector.json fields used here: selector (one of transpilation_study_v3.SELECTORS or
'sel_multiobjective'), allow_fractional (bool), mo_weights (dict, only for the multi-objective rule).
"""
import json

import numpy as np
import pandas as pd

import common as C
import swapnet as SN
import transpilation_study_v3 as T3

from hardware import H, load  # noqa: E402  (transpilation_study_v3 put effectiveness_study on sys.path)


def calibration_from_properties(props_dict):
    """C.Calibration from backend.properties().to_dict() (JSON round trip, as the stored snapshots)."""
    return C.Calibration(json.loads(json.dumps(props_dict, default=str)))


def day_state(cal, key='DAY'):
    tg, frac, cal, dead = SN.build_targets(cal)
    T3.STATE.setdefault('S', {})[key] = dict(
        target=tg, frac=frac, cal=cal, dead=dead,
        lines={n: SN.enumerate_lines(tg, n) for n in (6, 8)},
        lines_frac={n: SN.enumerate_lines(frac, n, kind='rzz') for n in (6, 8)})
    if 'plan' not in T3.STATE:
        T3.STATE.update(plan=load(H / 'plan.json'), order=load(H / 'round1/order.json'),
                        executed=C.load_campaign_circuits('expanded_round1'))
    return key


def pool_metrics(pub, key, allow_fractional):
    rows, compiled = [], {}
    for name, (family, thunk) in T3.candidate_thunks(pub, key).items():
        if T3.is_frac_name(name) and not allow_fractional:
            continue
        try:
            isa = thunk()
        except Exception as ex:  # recorded, never silently dropped
            rows.append(dict(candidate=name, family=family, error=repr(ex)[:300]))
            continue
        m = T3.candidate_metrics(isa, key, T3.is_frac_name(name))
        rows.append(dict(candidate=name, family=family, error=None, **m))
        compiled[name] = isa
    return pd.DataFrame(rows), compiled


def apply_rule(df, frozen):
    ok = df[df.error.isna() & ~df.uses_inoperable.astype(bool) & (df.unknown_ops == 0)].copy()
    if ok.empty:
        raise RuntimeError('no valid candidate')
    sel = frozen['selector']
    if sel == 'sel_multiobjective':
        w = [frozen['mo_weights'][f] for f in T3.MO_FEATURES]
        ok['neg_log_esp'] = -ok['log_esp']
        ok['mo_score'] = sum(wk * T3.minmax(ok, f) for wk, f in zip(w, T3.MO_FEATURES))
        return ok.sort_values(['mo_score', 'log_esp'], ascending=[True, False]).iloc[0]
    col, how = T3.SELECTORS[sel]
    gg = ok.sort_values([col, 'log_esp'], ascending=[True, False]) if how == 'min' \
        else ok.sort_values([col, 'two_qubit'], ascending=[False, True])
    return gg.iloc[0]


def select(plan_index, key, frozen):
    """Pick the circuit for one frozen logical circuit (plan index) under the calibration stored at `key`."""
    pub = T3.STATE['order'].index(plan_index) if plan_index in T3.STATE['order'] else None
    if pub is None:
        raise KeyError(plan_index)
    df, compiled = pool_metrics(pub, key, frozen.get('allow_fractional', False))
    best = apply_rule(df, frozen)
    return compiled[best.candidate], dict(candidate=best.candidate, family=best.family,
                                          physical=best.physical, log_esp=float(best.log_esp),
                                          two_qubit=int(best.two_qubit), pool=len(df))


def isa_violations(isa, target):
    """Instructions of `isa` that the live backend target does not support on those qubits."""
    bad = []
    for inst in isa.data:
        name = inst.operation.name
        if name == 'barrier':
            continue
        q = tuple(isa.find_bit(x).index for x in inst.qubits)
        if name not in target.operation_names or (target[name] and None not in target[name] and q not in target[name]):
            bad.append((name, q))
    return bad


def offline_check(snapshot, frozen, selection_csv, pubs=None):
    """Reproduce the offline study's choice under a stored snapshot (acceptance test of this module)."""
    key = day_state(C.load_snapshot(snapshot), key=f'CHECK_{snapshot}')
    sel = pd.read_csv(selection_csv)
    want = sel[(sel.snapshot == snapshot) & (sel.selector == frozen['selector'])].set_index('pub').candidate
    out = []
    for pub in (pubs if pubs is not None else want.index.tolist()):
        df, _ = pool_metrics(pub, key, True)  # the offline pool always contained the fractional candidates
        got = apply_rule(df, frozen).candidate
        out.append(dict(pub=pub, expected=want.loc[pub], got=got, match=got == want.loc[pub]))
    return pd.DataFrame(out)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='offline acceptance check of the frozen C3 selector')
    ap.add_argument('--snapshot', default='S5')
    ap.add_argument('--pubs', type=int, nargs='*')
    a = ap.parse_args()
    frozen = json.loads((C.OUT / 'v3' / 'frozen_selector.json').read_text(encoding='utf-8'))
    res = offline_check(a.snapshot, frozen, C.OUT / 'v3' / 'transpilation_v3_selection.csv', a.pubs)
    print(res.to_string(index=False))
    print('matches', int(res.match.sum()), '/', len(res))
    np.testing.assert_equal(bool(res.match.all()), True)
