"""869: large-cap book (live rules) beta to SPY and QQQ, marked to market daily (book() books P&L at exit only)."""
import sys, glob, numpy as np, pandas as pd, statsmodels.api as sm, yfinance as yf, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import bars15
C = pd.read_pickle('/home/claude/data833/c851.pkl')
def taken(Y):                                                   # 851 book() with the same rules, returning the trades it takes
    Y = Y.assign(k=-Y.RATIO, pr=0).sort_values(['entry', 'pr', 'k', 'h1', 'tk'], kind='stable')
    op, pend, real, hist, out = [], [], [0.0], [], []
    for ix, e, x, r, tk in zip(Y.index, Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values):
        for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr / 6); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
        if hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t_, h in hist if t_ < t0]; win = [h for t_, h in hist if t_ >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-.08): continue
        if len(op) >= 6 or any(k == tk for _, k in op): continue
        op.append((x, tk)); pend.append((x, r)); out.append(ix)
    return Y.loc[out]
T = taken(C); print(f"trades taken {len(T):,} (book() reports 3,524)")
bars = {}
for f in glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk in set(T.tk): bars[tk] = bars15(f)
days = pd.bdate_range(T.entry.min().normalize(), T.exit.max().normalize()); pnl = pd.Series(0.0, index=days); expo = pd.Series(0.0, index=days); miss = 0; chk = []
for r in T.itertuples():
    H = bars[r.tk]; e, x = pd.Timestamp(r.entry), pd.Timestamp(r.exit)
    k0 = H.index.searchsorted(e - pd.Timedelta('15min')); kx = H.index.searchsorted(x)
    if kx >= len(H) or k0 >= len(H): miss += 1; continue
    if H.index[k0] == e - pd.Timedelta('15min'): p0 = H.close.iat[k0]                     # entry at a bar's close
    elif H.index[k0] == e: p0 = H.open.iat[k0]                                            # 09:30 entries fill at the open
    else: miss += 1; continue
    px = H.open.iat[kx]; seg = H.iloc[k0:kx]; dc = seg.groupby(seg.index.normalize()).close.last()
    V = (dc / p0); xd = H.index[kx].normalize()
    path = V[V.index < xd].copy(); path[xd] = px / p0 - .0002
    inc = path.diff(); inc.iloc[0] = path.iloc[0] - 1.0
    pnl.loc[inc.index.intersection(days)] += inc[inc.index.isin(days)].values / 6; held = path.index[:-1] if len(path) > 1 else path.index
    expo.loc[days[(days >= e.normalize()) & (days < xd)]] += 1 / 6; chk.append((path.iloc[-1] - 1, r.ret))
chk = np.array(chk); print(f"marked to market: {len(chk):,} trades ({miss} unmatched) | mean trade {chk[:, 0].mean():+.3%} vs book ret {chk[:, 1].mean():+.3%}")
Yd = yf.download(['SPY', 'QQQ'], start='2019-07-01', end='2026-10-31', auto_adjust=True, progress=False)['Close']; B = Yd.pct_change().dropna()
D = pd.DataFrame({'book': pnl, 'expo': expo}).join(B, how='inner')
nav = (1 + D.book).cumprod(); dd = (nav / nav.cummax() - 1).min()
print(f"\nbook marked daily: CAGR {nav.iloc[-1] ** (252 / len(D)) - 1:+.1%}, vol {D.book.std() * np.sqrt(252):.1%}, max DD {dd:.1%} | SPY vol {D.SPY.std() * np.sqrt(252):.1%}, QQQ vol {D.QQQ.std() * np.sqrt(252):.1%} | average invested {D.expo.mean():.0%} of the book")
def fit(y, x):
    m = sm.OLS(y, sm.add_constant(x)).fit(); return m.params.iloc[1], m.params.iloc[0] * 252, m.rsquared
ERA = {'all 2019-26': (None, None), '2019-21': ('2019', '2021'), '2022-23': ('2022', '2023'), '2024-26': ('2024', '2026'), '2022 bear': ('2022', '2022')}
for bm in ('SPY', 'QQQ'):
    print(f"\n== beta to {bm} (daily) | weekly beta | correlation | alpha a year | up-day beta / down-day beta | beta per unit invested")
    for nm, (a, b) in ERA.items():
        x = D if a is None else D.loc[a:b]; be, al, r2 = fit(x.book, x[bm])
        w = (1 + x[['book', bm]]).resample('W-FRI').prod() - 1; bw = fit(w.book, w[bm])[0]
        up, dn = x[x[bm] > 0], x[x[bm] < 0]
        print(f"   {nm:12s} beta {be:.2f} | weekly {bw:.2f} | corr {x.book.corr(x[bm]):.2f} | alpha {al:+.1%} | up {fit(up.book, up[bm])[0]:.2f} / down {fit(dn.book, dn[bm])[0]:.2f} | per unit invested {be / x.expo.mean():.2f} (invested {x.expo.mean():.0%})")
D.to_pickle('/home/claude/data833/r869_book_daily.pkl')
