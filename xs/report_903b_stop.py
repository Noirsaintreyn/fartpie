# 903b: does the prop engine's protective stop (vector level at entry -/+ 1 x 15m ATR) help on the ETF flow trades? Exit variants: none (903), stop on a 15m CLOSE beyond it (Rey's Dec 9 rule), stop touch (fill at stop).
import sys; sys.path.insert(0, '/home/claude/fartpie/xs'); exec(open('/home/claude/fartpie/xs/report_903_index_flows.py').read().split('OUT = {}')[0])
OUT = {}
for name, f, tf in [('QQQ', '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/QQQ_5m_2018-01-01_2026-10-09.parquet', '5m'), ('SPY', '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/SPY_15m_2018-01-01_2026-08-15.parquet', '15m')]:
    q = rth15(f, tf); reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(q)))); reg = np.asarray(reg); lv = np.asarray(lv, float); atr = np.asarray(atr, float)
    T = pd.read_pickle('/home/claude/data902/r903.pkl')[name]; keep = {'QQQ': ('MEPM-V15', 'TOM-V15'), 'SPY': ('MEPM-V15', 'MEAM-V15', 'TOM-V15')}[name]; T = T[T.model.isin(keep)]
    rows = []
    for _, r in T.iterrows():
        i, j, sd = int(r.i_entry), int(r.i_exit), int(r.side); stop = lv[i] - sd * atr[i]; e = r.entry
        rc = rt = r.ret
        for k in range(i + 1, j + 1):
            if sd * (q.close.iat[k] - stop) < 0: rc = sd * (q.close.iat[k] / e - 1) - COST; break
        for k in range(i + 1, j + 1):
            if (sd > 0 and q.low.iat[k] <= stop) or (sd < 0 and q.high.iat[k] >= stop): rt = sd * (min(stop, q.open.iat[k]) / e - 1 if sd > 0 else max(stop, q.open.iat[k]) / e - 1) * 1 - COST; break
        rows.append(dict(yr=r.yr, h=r.h, base=r.ret, close_stop=rc, touch_stop=rt, dist=abs(e - stop) / e))
    X = pd.DataFrame(rows)
    print(f'{name} {len(X)} trades (posted models): stop distance median {X.dist.median():.2%}')
    for c in ['base', 'close_stop', 'touch_stop']:
        print(f'  {c:10s} mean {X[c].mean():+.3%}  train {X[X.h == "train"][c].mean():+.3%}  test {X[X.h == "test"][c].mean():+.3%}  worst {X[c].min():+.2%}  changed {int((X[c] != X.base).sum())}')
