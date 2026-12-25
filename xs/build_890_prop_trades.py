"""890: NY AM vector leg trades with full 5m paths for the prop rulebook engine (same leg as 866 VECTOR mode: 15m vector flip, signal bar closing
09:45 -> 11:30, max 2 a day, exit at the close of the 15m bar that flips back, or the last bar of the day). Also a FOMC version forced flat at 13:59."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_794_convexity.py').read(); exec(src[:src.index('def strat(')])
B = B.sort_values('q').reset_index(drop=True); B['day'] = B.q.dt.normalize()
reg, cB, endB = B.reg.values, B.close.values, B.end.values
FOMC = set(pd.to_datetime(open('xs/nq_context_guards.py').read().split("FOMC = pd.to_datetime('''")[1].split("'''")[0].split()))
Bd = {d: g.index.values for d, g in B.groupby('day')}; TR, ROWS = {}, []
for day in days:
    dts = pd.Timestamp(day)
    if dts in ROLL or day in ROLL or dts not in Bd: continue
    idx = Bd[dts]; g = G[day]; e5 = g.end.values; h5, l5, c5 = g.high.values, g.low.values, g.close.values
    n_tr, busy, tr = 0, None, []
    for i in idx:
        if i == 0 or n_tr >= 2: continue
        s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
        et = pd.Timestamp(endB[i]); hm = et.hour * 60 + et.minute
        if not s or not (585 <= hm <= 690) or (busy is not None and et < busy): continue
        ent = cB[i]; j = i + 1
        while j <= idx[-1] and reg[j] == reg[i]: j += 1
        j = min(j, idx[-1]); ex, xt = cB[j], endB[j]
        seg = (e5 > endB[i]) & (e5 <= xt)
        if not seg.any(): continue
        fav = np.where(s == 1, h5[seg] - ent, ent - l5[seg]); adv = np.where(s == 1, l5[seg] - ent, ent - h5[seg]); cl = s * (c5[seg] - ent)
        path = np.c_[fav, adv, cl] - [0, COST, COST]                     # costs charged against adverse / close so a breach includes them
        t = dict(pts=s * (ex - ent) - COST, path=path, side=s, entry=et, exit=pd.Timestamp(xt), pts_fomc=None, path_fomc=None)
        if dts in FOMC and pd.Timestamp(xt).hour * 60 + pd.Timestamp(xt).minute > 13 * 60 + 59:
            sf = seg & (e5 <= np.datetime64(dts + pd.Timedelta('13h59min')))
            if sf.any():
                k_ = np.where(sf)[0][-1]; pf = np.c_[np.where(s == 1, h5[sf] - ent, ent - l5[sf]), np.where(s == 1, l5[sf] - ent, ent - h5[sf]), s * (c5[sf] - ent)] - [0, COST, COST]
                t.update(pts_fomc=s * (c5[k_] - ent) - COST, path_fomc=pf)
        tr.append(t); n_tr += 1; busy = pd.Timestamp(xt)
        ROWS.append(dict(day=dts, side=s, pts=t['pts'], mfe=fav.max(), mae=adv.min(), bars=len(path), fomc_cut=t['pts_fomc'] is not None))
    TR[dts] = tr
DAYS = pd.DatetimeIndex(sorted(TR)); L = pd.DataFrame(ROWS); L['yr'] = L.day.dt.year
pickle.dump(dict(days=DAYS, trades=[TR[d] for d in DAYS], fomc=FOMC), open('/home/claude/data833/prop890_trades.pkl', 'wb'))
print(f"days {len(DAYS)} ({DAYS[0]:%Y-%m-%d} .. {DAYS[-1]:%Y-%m-%d}), trades {len(L)}, per trade {L.pts.mean():+.2f} pts | median MFE {L.mfe.median():.1f}, median MAE {L.mae.median():.1f} pts, "
      f"FOMC-cut trades {L.fomc_cut.sum()}")
print('pts per trade by year: ' + ' '.join(f"{y} {g.pts.mean():+.1f} ({len(g)})" for y, g in L.groupby('yr')))
