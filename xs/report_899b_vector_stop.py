import sys, os, numpy as np, pandas as pd
exec(open('xs/report_899_live_parity.py').read().split("R = pickle.load")[0])
reg2, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(q)))); lv = np.asarray(lv, float); atr = np.asarray(atr, float)
hi, lo = q.high.values, q.low.values
T = T.reset_index(drop=True); T['i_exit'] = T.i_exit.astype(int)
print(f'{len(T)} flow trades 2018-26, model total {T.pts.sum():+.0f} pts, mean {T.pts.mean():+.2f}, worst {T.pts.min():+.0f}')
print('distance from entry to the vector level at entry (pts): median %.0f, P90 %.0f | 1.0 x ADR disaster stop was ~%.0f' % (np.median(np.abs(T.entry - lv[T.i_entry])), np.percentile(np.abs(T.entry - lv[T.i_entry]), 90), 270))
for mode in ('fixed at entry', 'trailing'):
    for b in (0.0, .25, .5, 1.0):
        pts = []; hit = 0
        for r in T.itertuples():
            sd = r.side; res = r.pts
            for k in range(r.i_entry + 1, r.i_exit + 1):
                lvl = lv[r.i_entry] if mode == 'fixed at entry' else lv[k - 1]
                st = lvl - sd * b * atr[r.i_entry]
                if (sd > 0 and lo[k] <= st) or (sd < 0 and hi[k] >= st):
                    res = sd * (st - r.entry) - 1.0; hit += 1; break
            pts.append(res)
        pts = np.array(pts); print(f'  broker stop at vector level {mode:15s} - {b:.2f} x 15m ATR: stopped early {hit:3d}/{len(T)} | total {pts.sum():+6.0f} pts (model {T.pts.sum():+.0f}) | mean {pts.mean():+.2f} | worst {pts.min():+.0f}')
