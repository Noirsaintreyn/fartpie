"""Dec 10 2026 (Rey: 'update the backtest on the website' with the rewired risk management). Same trades and rules as xs/site_backtest_wide.py
(point-in-time S&P, options ratio >= 1.5, 6 slots, highest-ratio tie-break, sticky 1h stop, no buys after 14:00) with the 404 N2 own-vol gate
(15m realized vol 5d mean <= 20d mean at the prior close; unknown = take). Bars: lse_ohlcv_cache (latest file per name). Writes the daily book
returns for 4 variants (breaker 8% on/off x gate on/off) to xs/ext/site_gate_daily.parquet."""
import glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from collections import deque
N = 6; BRK = .08; COST = 2e-4
T = pd.read_parquet('xs/ext/wide_T.parquet'); T = T[T.sp & (T.ratio >= 1.5)].copy()
T = T.sort_values(['entry', 'ratio', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable')
OP, CL, G = {}, {}, {}
for tk in sorted(set(T.tk)):
    f = sorted(glob.glob(f'lse_ohlcv_cache/{tk}_15m_2018-01-01_*.parquet'))[-1]
    H = pd.read_parquet(f, columns=['datetime', 'open', 'close', 'volume']); H['dt'] = pd.to_datetime(H.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = H.dt.dt.hour * 60 + H.dt.dt.minute; H = H[(m >= 570) & (m < 960)].drop_duplicates('dt').sort_values('dt')
    OP[tk] = H.set_index('dt').open; CL[tk] = H.set_index('dt').close.groupby(lambda x: x.normalize()).last()
    d = H.dt.dt.normalize().values; c = np.log(H.close.values.astype(float)); r = np.r_[np.nan, np.diff(c)]; r[np.r_[True, d[1:] != d[:-1]]] = np.nan
    rv = pd.Series(r ** 2, index=pd.DatetimeIndex(d)).groupby(level=0).sum(min_count=1) ** .5; rv = rv.where(rv > 0)
    a, b = rv.rolling(5).mean(), rv.rolling(20).mean(); G[tk] = (a <= b).astype(float).where(a.notna() & b.notna())
def gate_ok(tk, e):
    s = G[tk]; k = s.index.searchsorted(pd.Timestamp(e).normalize()) - 1
    return True if k < 0 or s.iat[k] != s.iat[k] else bool(s.iat[k] == 1)
T['gate'] = [gate_ok(t, e) for t, e in zip(T.tk, T.entry)]
print(f'{len(T)} candidate trades, {T.tk.nunique()} names, own-vol gate open on {T.gate.mean():.0%}', flush=True)
def taken(brk, gate):
    op = []; pend = []; real = 0.0; hist = []; win = deque(); lvl0 = 0.0; out = []
    for e, x, r, tk, g in zip(T.entry.values, T.exit.values, T.ret.values, T.tk.values, T.gate.values):
        done = sorted([p for p in pend if p[0] <= e], key=lambda z: z[0]); pend = [p for p in pend if p[0] > e]
        for xt, rr in done: real += np.log1p(rr / N); hist.append((xt, real)); win.append((xt, real))
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        if brk and hist:
            t0 = e - np.timedelta64(28, 'D')
            while win and win[0][0] < t0: lvl0 = win.popleft()[1]
            if real - max([lvl0] + [h for _, h in win]) < np.log1p(-brk): continue
        if gate and not g: continue
        op.append(x); pend.append((x, r)); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
    return out
allc = pd.DataFrame(CL).sort_index(); D = allc.index[allc.index >= '2019-01-01']
def book(TK):
    Rr = pd.Series(0.0, index=D)
    for tk, e, x, r in TK:
        p0, p1 = OP[tk].get(e), OP[tk].get(x)
        if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
        d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
        path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
        rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
        Rr = Rr.add(rr.reindex(D).fillna(0) / N, fill_value=0)
    return Rr
out = {}
for brk, gate, nm in ((0.0, False, 'live_nobrk'), (BRK, False, 'brk8'), (0.0, True, 'gate'), (BRK, True, 'gate_brk8')):
    TK = taken(brk, gate); out[nm] = book(TK); e = (1 + out[nm]).cumprod(); y = (e.index[-1] - e.index[0]).days / 365.25
    print(f'{nm:11s} trades {len(TK):5d} | $1 -> {e.iloc[-1]:.2f} | CAGR {e.iloc[-1] ** (1 / y) - 1:+.1%} | maxDD {(e / e.cummax() - 1).min():.1%} | thru {e.index[-1].date()}', flush=True)
pd.DataFrame(out).to_parquet('xs/ext/site_gate_daily.parquet'); print('wrote xs/ext/site_gate_daily.parquet')
