"""Prop-firm evaluation simulator driven by the versioned rulebook (xs/prop_rules.py). Dec 25 2026.

Trades come in per trading day as dicts: pts (net of costs, per contract), path (n x 3 array of [favourable, adverse, close] excursions in points per 5m bar,
signed for the trade's side), and optional pts_fomc / path_fomc = the same trade forced flat at 13:59 ET (used only by rule versions with the FOMC news rule).
Within a 5m bar the favourable extreme is applied BEFORE the adverse one: the worst case for trailing drawdowns (a new peak, then the drop).
Money: $2 per point per MNQ; `micros` = MNQ contracts (capped by the step's max_micros).
"""
import numpy as np, pandas as pd
from prop_rules import S50

def run_step(step, trades, days, k0, micros, fomc, max_cal_days=None):
    """one evaluation step from day index k0 -> (outcome 'pass'|'fail'|'open', k_end, cause)"""
    mll, lock_lvl = step['mll'], S50 + step['lock']; dd = step['dd']
    bal, floor, peak_eod, peak_in = S50, S50 - mll, S50, S50
    best, ndays, wk, wk_pnl = 0.0, 0, None, 0.0
    usd = 2.0 * min(micros, step['max_micros'])
    for k in range(k0, len(days)):
        d = days[k]
        if max_cal_days is not None and (d - days[k0]).days > max_cal_days: return 'open', k, None
        w = d.isocalendar()[:2]
        if w != wk: wk, wk_pnl = w, 0.0
        real, stopped = 0.0, False
        for t in trades[k]:
            pts, path = (t['pts_fomc'], t['path_fomc']) if (step['news_fomc'] and d in fomc and t.get('pts_fomc') is not None) else (t['pts'], t['path'])
            hit = False
            for fav, adv, cl in path:
                if dd == 'INTRADAY_TRAIL':
                    peak_in = max(peak_in, bal + real + fav * usd)
                    if floor < lock_lvl: floor = max(floor, min(peak_in - mll, lock_lvl))
                eq_lo = bal + real + adv * usd
                if dd != 'EOD_TRAIL_EOD_CHECK' and eq_lo <= floor: return 'fail', k, 'max loss'
                if step['dll'] is not None and real + adv * usd <= -step['dll']:
                    if step['dll_mode'] == 'hard': return 'fail', k, 'daily loss'
                    real, stopped, hit = -step['dll'], True, True; break
            if hit: break
            real += pts * usd
        bal += real; wk_pnl += real; ndays += len(trades[k]) > 0; best = max(best, real)
        if dd == 'EOD_TRAIL_EOD_CHECK' and bal <= floor: return 'fail', k, 'max loss (close)'
        if step['wll'] is not None and wk_pnl <= -step['wll'] and not (step['wll_off_at_lock'] and floor >= lock_lvl): return 'fail', k, 'weekly loss'
        prof = bal - S50
        if prof >= step['target'] and (step['consistency'] is None or best <= step['consistency'] * prof) and ndays >= step['min_days']: return 'pass', k, None
        if dd in ('EOD_TRAIL_EOD_CHECK', 'EOD_TRAIL_RT'):
            peak_eod = max(peak_eod, bal)
            if floor < lock_lvl: floor = max(floor, min(peak_eod - mll, lock_lvl))
        elif dd == 'INTRADAY_TRAIL':
            peak_in = max(peak_in, bal)
            if floor < lock_lvl: floor = max(floor, min(peak_in - mll, lock_lvl))
    return 'open', len(days), None

def run_eval(version, trades, days, k0, micros, fomc, horizon_days=90, resets=False, version_fn=None):
    """walk the version's steps from k0; with resets=True a failed attempt restarts the next trading day (rules of that day if version_fn is given)
    -> dict(outcome, k_end, cause, step, resets, first_outcome, first_k, first_cause)"""
    end_day = days[k0] + pd.Timedelta(days=horizon_days); k, v, nres, first = k0, version, 0, None
    while k < len(days) and days[k] <= end_day:
        si, kk, out, cause = 0, k, None, None
        while si < len(v['steps']):
            out, kk, cause = run_step(v['steps'][si], trades, days, kk, micros, fomc, max_cal_days=(end_day - days[kk]).days if kk < len(days) else 0)
            if out != 'pass': break
            si += 1; kk += 1
            if si < len(v['steps']) and (kk >= len(days) or days[kk] > end_day): out = 'open'; break
        if out == 'pass': kk = kk - 1
        if first is None: first = (out, kk, cause, si)
        if out != 'fail' or not resets: return dict(outcome=out, k_end=kk, cause=cause, step=si, resets=nres, first_outcome=first[0], first_k=first[1], first_cause=first[2])
        nres += 1; k = kk + 1
        if version_fn is not None and k < len(days):
            v2 = version_fn(days[k])
            if v2 is not None: v = v2
    return dict(outcome='open', k_end=k, cause=None, step=0, resets=nres, first_outcome=first[0] if first else 'open', first_k=first[1] if first else k,
                first_cause=first[2] if first else None)

def status_at(res, days, k0, cal):
    """status of the FIRST attempt (one eval bought) at `cal` calendar days: pass / fail / running"""
    o, k = res['first_outcome'], res['first_k']
    if o in ('pass', 'fail') and k < len(days) and (days[k] - days[k0]).days <= cal: return o
    return 'running'

if __name__ == '__main__':                         # unit tests on hand-built paths
    from prop_rules import STEP
    days = pd.DatetimeIndex(pd.bdate_range('2024-01-01', periods=6)); fomc = set()
    def T(path, pts): return [dict(pts=pts, path=np.array(path, float))]
    # day 1: trade runs +150 pts then gives back to +20 (10 MNQ = $20/pt -> peak +3,000 open, close +400); day 2: -60 pts
    tr = [T([[150, 0, 140], [140, 20, 20]], 20), T([[0, -60, -60]], -60)] + [[] for _ in range(4)]
    eod = STEP(dd='EOD_TRAIL_RT', min_days=1); intr = STEP(dd='INTRADAY_TRAIL', min_days=1)
    a = run_step(eod, tr, days, 0, 10, fomc); b = run_step(intr, tr, days, 0, 10, fomc)
    print('EOD trailing   :', a, '(expected: survives - the floor only moves to 48,400 after day 1)')
    print('INTRADAY trail :', b, '(expected: fail on day 1 - peak 53,000 -> floor 50,000 (locked), then the drop to +400 breaches)')
    assert a[0] == 'open' and b[0] == 'fail' and b[1] == 0
    dl = STEP(dd='EOD_TRAIL_RT', dll=1000.0, dll_mode='soft', min_days=1); tr2 = [T([[0, -55, -55]], -55)] + [[] for _ in range(5)]
    c = run_step(dl, tr2, days, 0, 10, fomc); print('soft DLL       :', c, '(expected: open - day capped at -$1,000, balance 49,000 > floor 48,000)'); assert c[0] == 'open'
    ec = STEP(dd='EOD_TRAIL_EOD_CHECK', min_days=1); tr3 = [T([[0, -110, -40]], -40)] + [[] for _ in range(5)]
    e1 = run_step(ec, tr3, days, 0, 10, fomc); e2 = run_step(eod, tr3, days, 0, 10, fomc)
    print('EOD check only :', e1, '| real-time check:', e2, '(expected: EOD-check survives a -$2,200 intraday dip that closes -$800; real-time fails)')
    assert e1[0] == 'open' and e2[0] == 'fail'
    cs = STEP(dd='EOD_TRAIL_RT', consistency=.5, min_days=1); tr4 = [T([[160, 0, 160]], 160), T([[20, 0, 20]], 20)] + [[] for _ in range(4)]
    f = run_step(cs, tr4, days, 0, 10, fomc); print('consistency 50%:', f, '(expected: no pass - best day $3,200 > 50% of $3,600)'); assert f[0] == 'open'
    print('all engine tests passed')
