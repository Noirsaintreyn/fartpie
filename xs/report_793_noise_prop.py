"""793: noise band remodelled for prop convexity (vector exit, vector-agree entry, long-only, size, E2 eval policy) in a self-contained LucidFlex 50K sim. Declared in IDEOLOGY.md before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
src = open('xs/report_790_noise_band_index.py').read(); exec(src[:src.index("def run(")])          # load()
COST, PV, K41 = 0.75, 20.0, 41.0
d = load('QQQ_5m_2018-01-01_2026-10-09.parquet', 5)
# 15m vector from the 5m bars (09:30-anchored), known at each 5m bar's close once its 15m bar has completed
d['q'] = d.dt.dt.floor('15min'); B = d.groupby('q').agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).reset_index()
reg = np.asarray(run_state_machine(B[['open', 'high', 'low', 'close']].assign(datetime=B.q))[0]); B['end'] = B.q + pd.Timedelta('15min'); B['reg'] = reg
k = np.searchsorted(B.end.values, d.end.values, side='right') - 1; d['vec'] = np.where(k >= 0, B.reg.values[np.clip(k, 0, None)], 0)
days = sorted(d.day.unique()); G = {kk: g for kk, g in d.groupby('day')}
def strat(exit_mode, entry_vec, long_only):
    """{day: [net NQ pts per trade at 1 mini, in order]}"""
    mv, out, prev_close = {}, {}, None
    for di, day in enumerate(days):
        g = G[day]; o = g.open.iloc[0]; c = g.close.values; slots = g.slot.values; vec = g.vec.values
        tp = (g.high + g.low + g.close).values / 3; v = g.volume.values.astype(float); vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        if len(g) < 20: prev_close = c[-1]; continue
        mv[day] = dict(zip(slots, np.abs(c / o - 1))); hist = [mv[x] for x in days[max(0, di - 14):di] if x in mv]
        if len(hist) < 14 or prev_close is None: prev_close = c[-1]; continue
        sig = {s: np.mean([h[s] for h in hist if s in h]) for s in slots}; ub_b, lb_b = max(o, prev_close), min(o, prev_close)
        pos, ent, tr = 0, None, []
        for i, s in enumerate(slots):
            if s > 960: break
            ub, lb = ub_b * (1 + sig[s]), lb_b * (1 - sig[s]); px = c[i]; dec = 600 <= s <= 930 and s % 30 == 0
            if pos and exit_mode == 'vx' and s % 15 == 0 and vec[i] == -pos: tr.append(pos * (px - ent)); pos = 0
            if pos and exit_mode == 'vwap' and dec and ((pos == 1 and px < max(ub, vw[i])) or (pos == -1 and px > min(lb, vw[i]))): tr.append(pos * (px - ent)); pos = 0
            if not pos and dec:
                if px > ub and (not entry_vec or vec[i] == 1): pos, ent = 1, px
                elif px < lb and not long_only and (not entry_vec or vec[i] == -1): pos, ent = -1, px
        if pos: tr.append(pos * (c[-1] - ent))
        if tr: out[day] = [t * K41 - COST for t in tr]
        prev_close = c[-1]
    return out
DAYS = [pd.Timestamp(x) for x in days]
def evalsim(T, size, policy, cons=0.5):
    """per start: (pass day index or None, bust day index or None)"""
    res = []
    for st in range(30, len(DAYS) - 1, 2):
        bal, peak, floor, best, out = 50000.0, 50000.0, 48000.0, 0.0, None
        for j in range(st, len(DAYS)):
            c_ = max(0.0, (bal - floor) / 2000.0); m = min(1.0, max(0.3, c_ * c_)) if policy == 'E2' else 1.0
            n = round(size * m, 1); day = 0.0; dead = False
            for p in T.get(DAYS[j], []):
                if day <= -1000: break
                day += p * PV * n
                if bal + day <= floor: dead = True; break
            bal += day; best = max(best, day)
            if dead or bal <= floor: out = ('bust', j); break
            prof = bal - 50000
            if prof >= 3000 and best <= cons * prof: out = ('pass', j); break
            peak = max(peak, bal); floor = max(floor, peak - 2000)
        res.append((DAYS[st], out))
    return res
def fundsim(T, size):
    res = []
    for st in range(30, len(DAYS) - 1, 2):
        bal, peak, floor, locked, ok, paid, pays, out = 50000.0, 50000.0, 48000.0, False, 0, 0.0, [], None
        for j in range(st, len(DAYS)):
            prof = bal - 50000; cap = 2 if prof < 1500 else 3 if prof < 3000 else 4; n = min(size, cap); day = 0.0; dead = False
            for p in T.get(DAYS[j], []):
                if day <= -1000: break
                day += p * PV * n
                if bal + day <= floor: dead = True; break
            bal += day; ok += day >= 150
            if dead or bal <= floor: out = ('bust', j); break
            if not locked: peak = max(peak, bal); floor = max(floor, peak - 2000)
            amt = min(0.5 * (bal - 50000), 2000.0)
            if ok >= 5 and amt >= 500:
                bal -= amt; paid += amt; pays.append(j); ok = 0
                if not locked: locked, floor = True, 50100.0
                if len(pays) >= 5: out = ('done', j); break
        res.append((DAYS[st], out, paid, pays))
    return res
def eval_stats(R, a, b):
    X = [(s, o) for s, o in R if a <= s.year <= b]; n = len(X); row = []
    for dd in (30, 60, 90):
        lim = lambda s: s + pd.Timedelta(days=dd)
        p = sum(1 for s, o in X if o and o[0] == 'pass' and DAYS[o[1]] <= lim(s)); bu = sum(1 for s, o in X if o and o[0] == 'bust' and DAYS[o[1]] <= lim(s))
        row.append((p / n, bu / n, 1 - (p + bu) / n))
    fin = sum(1 for s, o in X if o and o[0] == 'pass') / n
    return row, fin, n
def fund_stats(R, a, b):
    X = [r for r in R if a <= r[0].year <= b]; n = len(X); alive = []
    for dd in (30, 60, 90): alive.append(sum(1 for s, o, p_, ps in X if not (o and o[0] == 'bust' and DAYS[o[1]] <= s + pd.Timedelta(days=dd))) / n)
    return alive, sum(1 for r in X if r[2] > 0) / n, np.mean([r[2] for r in X]), np.mean([len(r[3]) for r in X]), n
VARS = {}
for nm, em, ev in (('NB-VWAP', 'vwap', False), ('NB-VX', 'vx', False), ('NB+V-VX', 'vx', True)):
    for lo in (False, True): VARS[f"{nm}{' long' if lo else ''}"] = strat(em, ev, lo)
print('793 strategies at 1 mini (NQ pts net per day, all days):')
for k_, T in VARS.items():
    s = pd.Series({dd: sum(v) for dd, v in T.items()}).reindex(DAYS).fillna(0); y = s.index.year
    sh = s.mean() / s.std() * np.sqrt(252); cum = s.cumsum()
    print(f"  {k_:16s} trades {sum(len(v) for v in T.values()):5d} | per day 2018-21 {s[(y <= 2021)].mean():+.1f} / 2022-23 {s[(y >= 2022) & (y <= 2023)].mean():+.1f} / 2024-26 {s[y >= 2024].mean():+.1f} | Sharpe {sh:.2f} | max DD {(cum - cum.cummax()).min():,.0f} pts | worst day {s.min():,.0f}")
print('\nEVAL (LucidFlex 50K, consistency 50%): pass% by 90 days, 2018-21 starts | 2022-25 starts')
ER = {}
for k_, T in VARS.items():
    for size in (1, 2, 3):
        for pol in ('FLAT', 'E2'):
            R = evalsim(T, size, pol); ER[(k_, size, pol)] = R
            r1, f1, _ = eval_stats(R, 2018, 2021); r2, f2, _ = eval_stats(R, 2022, 2025)
            print(f"  {k_:16s} {size} mini {pol:4s} | pass by 90d {r1[2][0]:.0%} (bust {r1[2][1]:.0%}) | {r2[2][0]:.0%} (bust {r2[2][1]:.0%}) | ever passed {f1:.0%} | {f2:.0%}")
best_e = max(ER, key=lambda k_: eval_stats(ER[k_], 2018, 2021)[0][2][0]); print(f"\n  picked on 2018-21 (pass by 90d): {best_e}")
for lab, a, b in (('2018-21 starts', 2018, 2021), ('2022-25 starts', 2022, 2025), ('2026 starts', 2026, 2026)):
    r, f, n = eval_stats(ER[best_e], a, b)
    if n: print(f"   {lab:15s} n {n:3d} | " + ' | '.join(f"{dd}d passed {p:.0%} busted {bu:.0%} running {ru:.0%}" for dd, (p, bu, ru) in zip((30, 60, 90), r)) + f" | ever passed {f:.0%}")
print('\nFUNDED (LucidFlex 50K, F0 x1 with the 2/3/4-mini scaling): $ paid per funded account, 2018-21 | 2022-25 starts')
FR = {}
for k_, T in VARS.items():
    for size in (1, 2, 3, 4):
        R = fundsim(T, size); FR[(k_, size)] = R
        a1, p1, d1, n1, _ = fund_stats(R, 2018, 2021); a2, p2, d2, n2, _ = fund_stats(R, 2022, 2025)
        print(f"  {k_:16s} {size} mini | paid once {p1:.0%} | {p2:.0%} | $ per account {d1:,.0f} | {d2:,.0f} | payouts {n1:.2f} | {n2:.2f} | alive 90d {a1[2]:.0%} | {a2[2]:.0%}")
best_f = max(FR, key=lambda k_: fund_stats(FR[k_], 2018, 2021)[2]); print(f"\n  picked on 2018-21 ($ per funded account): {best_f}")
for lab, a, b in (('2018-21 starts', 2018, 2021), ('2022-25 starts', 2022, 2025), ('2026 starts', 2026, 2026)):
    al, p, dl, np_, n = fund_stats(FR[best_f], a, b)
    if n: print(f"   {lab:15s} n {n:3d} | alive 30/60/90d {al[0]:.0%} / {al[1]:.0%} / {al[2]:.0%} | paid once {p:.0%} | payouts {np_:.2f} | $ paid per account {dl:,.0f}")
# 40% consistency (standard) for the picked eval variant
R40 = evalsim(VARS[best_e[0]], best_e[1], best_e[2], cons=0.4)
print('\n  picked eval at 40% consistency: ' + ' | '.join(f"{lab} pass by 90d {eval_stats(R40, a, b)[0][2][0]:.0%}" for lab, a, b in (('2018-21', 2018, 2021), ('2022-25', 2022, 2025))))
# ---- 793b: smaller than 1 mini (declared after 793's read-outs, before this run)
print('\n793b: 0.3 / 0.5 mini (3 / 5 MNQ)')
for k_ in ('NB+V-VX long', 'NB-VX long', 'NB-VX'):
    for size in (0.3, 0.5):
        for pol in ('FLAT', 'E2'):
            R = evalsim(VARS[k_], size, pol)
            print(f"  EVAL {k_:13s} {size} mini {pol:4s} | " + ' || '.join(f"{lab} by 30/60/90d passed {r[0][0]:.0%}/{r[1][0]:.0%}/{r[2][0]:.0%} busted {r[2][1]:.0%} running {r[2][2]:.0%}, ever {f:.0%}" for lab, (r, f, n) in (('18-21', eval_stats(R, 2018, 2021)), ('22-25', eval_stats(R, 2022, 2025)))))
        R = fundsim(VARS[k_], size)
        print(f"  FUND {k_:13s} {size} mini      | " + ' || '.join(f"{lab} alive 30/60/90d {al[0]:.0%}/{al[1]:.0%}/{al[2]:.0%} paid once {p:.0%} payouts {np_:.2f} $/acct {dl:,.0f}" for lab, (al, p, dl, np_, n) in (('18-21', fund_stats(R, 2018, 2021)), ('22-25', fund_stats(R, 2022, 2025)))))
