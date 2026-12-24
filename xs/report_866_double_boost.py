"""866: DOUBLE-flip size boost on the NQ vector leg through the 794 LucidFlex 50K eval / funded sim (IDEOLOGY 866)."""
import sys, itertools, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_794_convexity.py').read()
exec(src[:src.index('def strat(')])                                    # data: X (5m RTH), B (15m with reg), days, G, ROLL
exec(src[src.index('DAYS = '):src.index('def era(')])                  # DAYS, STARTS, run_day, eval_one, fund_one
exec(src[src.index('def era('):src.index('STR = {')])                  # era, eval_rep
exec(src[src.index('def fund_rep('):src.index('for nm, size, pre')])   # fund_rep
def run_day(T, j, n, bal, floor, dstop, cap):                          # same as 794 but each trade carries a size multiplier
    day = 0.0
    for p, mae, mult in T.get(DAYS[j], []):
        if mult == 0: continue
        k = max(1, int(round(n * mult)))
        if day <= -dstop or (cap and day >= cap): break
        if bal + day + mae * PT * k <= floor: return day + mae * PT * k, True
        day += p * PT * k
    return day, bal + day <= floor
B = B.sort_values('q').reset_index(drop=True); B['day'] = B.q.dt.normalize(); B['sma'] = B.close.rolling(200).mean()
reg, cB, sma = B.reg.values, B.close.values, B.sma.values; endB = B.end.values
def state(i, s):
    if not sma[i] == sma[i]: return None
    x = s * (cB - sma)
    if x[i] <= 0: return 'AGAINST'
    cr = np.where((x[max(1, i - 10):i + 1] > 0) & (x[max(0, i - 11):i] <= 0))[0]
    return 'DOUBLE' if len(cr) and (i - (max(1, i - 10) + cr[-1])) <= 2 else 'WITH'
legs = {'ALGO': {}, 'VECTOR': {}}; rows = []
Bd = {d: g.index.values for d, g in B.groupby('day')}
for day in days:
    dts = pd.Timestamp(day)
    if dts in ROLL or day in ROLL or dts not in Bd: continue
    idx = Bd[dts]; g = G[day]; e5 = g.end.values; h5, l5, c5 = g.high.values, g.low.values, g.close.values
    for mode in ('ALGO', 'VECTOR'):
        n_tr, busy_until, tr = 0, None, []
        for i in idx:
            if i == 0 or n_tr >= 2: continue
            s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
            et = pd.Timestamp(endB[i]); hm = et.hour * 60 + et.minute
            if not s or not (585 <= hm <= 690) or (busy_until is not None and et < busy_until): continue
            st = state(i, s)
            if st is None: continue
            ent = cB[i]; k0 = np.searchsorted(e5, endB[i], 'right')          # first 5m bar after the signal bar's close
            if mode == 'ALGO':
                ex, xt = None, None
                for k in range(k0, len(e5)):
                    if s * ((l5[k] if s == 1 else h5[k]) - ent) <= -50: ex, xt = ent - s * 50, e5[k]; break
                    if s * ((h5[k] if s == 1 else l5[k]) - ent) >= 75: ex, xt = ent + s * 75, e5[k]; break
                    if pd.Timestamp(e5[k]).hour * 60 + pd.Timestamp(e5[k]).minute >= 720: ex, xt = c5[k], e5[k]; break
                if ex is None: ex, xt = c5[-1], e5[-1]
            else:
                j = i + 1
                while j <= idx[-1] and reg[j] == reg[i]: j += 1
                j = min(j, idx[-1]); ex, xt = cB[j], endB[j]
            seg = (e5 > endB[i]) & (e5 <= xt); mae = (l5[seg].min() - ent if s == 1 else ent - h5[seg].max()) if seg.any() else 0.0
            pts = s * (ex - ent) - COST; tr.append((pts, min(0.0, mae) - COST, st)); n_tr += 1; busy_until = pd.Timestamp(xt)
            rows.append(dict(mode=mode, day=dts, st=st, side=s, pts=pts))
        if tr: legs[mode][dts] = tr
L = pd.DataFrame(rows); L['yr'] = L.day.dt.year
L['era'] = np.select([L.yr <= 2017, L.yr == 2018, L.yr <= 2021, L.yr <= 2025], ['2017', 'test 2018', 'train 19-21', 'test 22-25'], '2026')
print("LEG, points per contract per trade by 200 MA state:")
for mode, g in L.groupby('mode'):
    print(f"  {mode:6s} {len(g):,} trades ({len(g) / g.day.nunique():.2f}/trade-day), all {g.pts.mean():+.2f} | " + ' | '.join(f"{s} {len(x) / len(g):.0%} {x.pts.mean():+.2f} [" + ' '.join(f"{e} {y.pts.mean():+.1f}" for e, y in x.groupby('era')) + ']' for s, x in g.groupby('st')))
BOOST = {'BASE': {}, 'D-ONLY': {'AGAINST': 0, 'WITH': 0}, 'D-ONLY x2': {'DOUBLE': 2.0, 'AGAINST': 0, 'WITH': 0}, 'D1.5': {'DOUBLE': 1.5}, 'D2': {'DOUBLE': 2.0}, 'D1.5/A.5': {'DOUBLE': 1.5, 'AGAINST': .5}, 'D2/A.5': {'DOUBLE': 2.0, 'AGAINST': .5}}
def with_mult(T, b): return {d: [(p, m, BOOST[b].get(st, 1.0)) for p, m, st in tr] for d, tr in T.items()}
E = ('train 19-21', 'test 2018', 'test 22-25', '2026')
for mode in ('ALGO', 'VECTOR'):
    for size in (3, 5, 10):
        print(f"\n===== {mode} exits, base {size} MNQ")
        for b in BOOST:
            T = with_mult(legs[mode], b)
            ev = eval_rep([(st, eval_one(T, st, size, 'FLAT', 1000.0, 0)) for st in STARTS])
            fu = fund_rep([(st, fund_one(T, st, size, 'FLAT', 0, 500.0)) for st in STARTS])
            print(f"  {b:9s} EVAL  " + ' | '.join(f"{e}: pass {ev[e]['row'][30][0]:.0%}/{ev[e]['row'][60][0]:.0%}/{ev[e]['row'][90][0]:.0%} bust {ev[e]['row'][90][1]:.0%} running {ev[e]['row'][90][2]:.0%}" for e in E if e in ev))
            print(f"  {'':9s} FUND  " + ' | '.join(f"{e}: alive {fu[e]['alive'][30]:.0%}/{fu[e]['alive'][60]:.0%}/{fu[e]['alive'][90]:.0%} paid {fu[e]['paid']:.0%} pays {fu[e]['npay']:.1f} $180d {fu[e]['d180']:,.0f}" for e in E if e in fu))
pd.to_pickle(dict(L=L, legs=legs), '/home/claude/data833/r866.pkl')
