# 902 T3: single-stock levered ETF close rebalancing (lc 15m tape) + LEVC flag on lc bull flips.
import sys; sys.path.insert(0, '/home/claude/fartpie/xs')
import pandas as pd, numpy as np, glob
from lib902 import bulls, overlay, tstat
LEV = set('TSLA NVDA AMD COIN PLTR AAPL AMZN META MSFT GOOGL SMCI MU AVGO NFLX HOOD'.split()); T0 = pd.Timestamp('2022-08-09')
rows, TH = [], {}
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk in ('SPY', 'QQQ'): continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    x = x.drop_duplicates('datetime').set_index('datetime').sort_index()
    tm = x.index.time; d = x.index.normalize()
    o = x.open[tm == pd.Timestamp('09:30').time()]; o.index = o.index.normalize()
    p = x.close[tm == pd.Timestamp('15:15').time()]; p.index = p.index.normalize()
    c = x.close[tm == pd.Timestamp('15:45').time()]; c.index = c.index.normalize()
    D = pd.concat(dict(o=o, p=p, c=c), axis=1).dropna(); D = D[(D.o > 0)]
    D['m'] = D.p / D.o - 1; D['cont'] = (D.c / D.p - 1) * np.sign(D.m) * 1e4; D['up'] = D.m > 0
    D['yr'] = D.index.year; D['big'] = D.groupby('yr').m.transform(lambda s: s.abs() >= s.abs().quantile(.9))
    D['thr'] = D.m.abs().rolling(250, min_periods=120).quantile(.9).shift(1)   # causal threshold for the live flag
    D['tk'] = tk; rows.append(D); TH[tk] = D
D = pd.concat(rows); D['lev'] = D.tk.isin(LEV); D['post'] = D.index >= T0
print('T3 raw: 15:30->16:00 continuation in the direction of the day move (bp), big-move days (top tenth |open->15:30| per name-year)')
g = D[D.big].groupby(['lev', 'post']).cont.agg(['size', 'mean', tstat]).rename(columns={'tstat': 't'}); print(g.round(2))
dd = (g.loc[(True, True), 'mean'] - g.loc[(True, False), 'mean']) - (g.loc[(False, True), 'mean'] - g.loc[(False, False), 'mean'])
print(f'difference-in-differences (lev post-pre) - (rest post-pre): {dd:+.2f} bp')
print('by year, levered-heavy big days (bp, n):', ' '.join(f"{y}:{v['mean']:+.1f}({int(v['size'])})" for y, v in D[D.big & D.lev].groupby('yr').cont.agg(['mean', 'size']).iterrows()))
print('by year, rest big days (bp, n):', ' '.join(f"{y}:{v['mean']:+.1f}({int(v['size'])})" for y, v in D[D.big & ~D.lev].groupby('yr').cont.agg(['mean', 'size']).iterrows()))
print('up vs down big days, lev post:', D[D.big & D.lev & D.post].groupby('up').cont.agg(['size', 'mean']).round(2).to_dict('index'))
print('all days (not just big), lev post vs pre:', D[D.lev].groupby('post').cont.agg(['size', 'mean']).round(2).to_dict('index'))
# ---- LEVC flag on bull flips
B = bulls(); B = B[B.book == 'lc'].copy()
B['bar_close'] = B.t + pd.to_timedelta(np.where(B.tf == '15m', 15, 60), unit='min')
late = (B.bar_close.dt.time >= pd.Timestamp('15:00').time()) & (B.bar_close.dt.time <= pd.Timestamp('15:45').time())
TT = pd.concat([v[['o', 'thr']].assign(tk=k) for k, v in TH.items()]).reset_index().rename(columns={'index': 'd', 'datetime': 'd'})
TT.columns = ['d', 'o', 'thr', 'tk']
B = B.merge(TT, on=['tk', 'd'], how='left'); B['mv'] = B.px / B.o - 1
cond = late.values & (B.mv >= B.thr).values & B.tk.isin(LEV).values
B['LEVC'] = cond & (B.t >= T0).values; B['LEVC_pre'] = cond & (B.t < T0).values
print('\nLEVC overlay (post Aug 2022; halves = Aug22-2024 / 2025-26):')
P = B[B.t >= T0].copy(); R1 = overlay(P, P.LEVC, 'LEVC', halves=np.where(P.yr <= 2024, 'p1', 'p2'))
print('\nplacebo, same rule before Aug 2022:'); Q = B[B.t < T0].copy(); R0 = overlay(Q, Q.LEVC_pre, 'LEVC_pre', by_era=False)
print('\ntighter control: late-day bull flips only (same window), post Aug 2022:')
L = P[((P.bar_close.dt.time >= pd.Timestamp('15:00').time()) & (P.bar_close.dt.time <= pd.Timestamp('15:45').time()))]
overlay(L, L.LEVC, 'LEVC|late', by_era=False, halves=np.where(L.yr <= 2024, 'p1', 'p2'))
print('\nsame rule on non-levered names (post): ')
NL = cond.copy(); NL2 = late.values & (B.mv >= B.thr).values & ~B.tk.isin(LEV).values & (B.t >= T0).values
P2 = B[B.t >= T0]; overlay(P2, pd.Series(NL2[(B.t >= T0).values], index=P2.index), 'LATEBIG_nonlev', by_era=False, halves=np.where(P2.yr <= 2024, 'p1', 'p2'))
pd.to_pickle(dict(D=D, B=B[['t', 'tk', 'tf', 'net', 'LEVC', 'LEVC_pre']]), '/home/claude/data902/r902c.pkl')
