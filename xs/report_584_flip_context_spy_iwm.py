"""Report 584 (Dec 1 2026): Rey: "does spy position to ema or the stock dropped or iwm relativity" matter for flips. DECLARED BEFORE RESULTS.
Mechanism: a sub-$5 flip is a relief bounce; it should carry further when the tape pays risk (SPY above its 21 EMA, IWM small caps above their 21 EMA) and when the stock is not simply falling faster than small caps (rel strength vs IWM).
H1 SPY close > 21 EMA at the flip. H2 IWM close > 21 EMA. H3 stock 20d return minus IWM 20d return in the top vs bottom third (cuts from 2019-21). H4 stock drop = DD60 worst third (cut from 2019-21; as 583).
Sample: flips517.pkl (1,504 sub-$5 daily vector flips 2019-2026-02; 2018 absent -> test = 2022+). Metrics: reach+20% (PEAK), median vector exit r, give-back. Month-block bootstrap on (condition minus complement), test pool.
"""
import pandas as pd, numpy as np, yfinance as yf
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
f = pd.read_pickle(S + 'flips517.pkl'); f['d'] = pd.to_datetime(f.d); D = pd.read_pickle(S + 'wide_daily_ohlcv.pkl')
iwm = yf.download('IWM', start='2018-06-01', end='2026-03-15', auto_adjust=True, progress=False).close if False else yf.download('IWM', start='2018-06-01', end='2026-03-15', auto_adjust=True, progress=False)['Close'].squeeze()
iwm.index = pd.DatetimeIndex(iwm.index).tz_localize(None); spy = D['SPY'].close.copy(); spy.index = pd.DatetimeIndex(spy.index)
ab = lambda s: (s > s.ewm(span=21, adjust=False).mean()).astype(float)
spyE, iwmE = ab(spy), ab(iwm); iwm20 = iwm.pct_change(20)
rows = []
for tk, g in f.groupby('tk'):
    q = D.get(tk)
    if q is None: continue
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index)
    x = pd.DataFrame(dict(DD60=q.close / q.high.shift().rolling(60, min_periods=40).max() - 1, R20=q.close.pct_change(20)))
    rows.append(g.merge(x, left_on='d', right_index=True))
G = pd.concat(rows); G['spyE'] = G.d.map(spyE); G['iwmE'] = G.d.map(iwmE); G['rel'] = G.R20 - G.d.map(iwm20); G = G.dropna(subset=['DD60', 'rel', 'spyE', 'iwmE']); G['gb'] = G.PEAK - G.r
tr = G.yr.between(2019, 2021); lo, hi = G.loc[tr, 'rel'].quantile([1 / 3, 2 / 3]); dd = G.loc[tr, 'DD60'].quantile(1 / 3)
G['relhi'] = (G.rel >= hi).astype(int); G['rello'] = (G.rel <= lo).astype(int); G['deep'] = (G.DD60 <= dd).astype(int)
T = G[G.yr >= 2022].copy(); T['mo'] = T.d.dt.to_period('M'); byM = {m: g for m, g in T.groupby('mo')}; mos = list(byM); rng = np.random.default_rng(584)
print(f'flips {len(G)} (test pool 2022+ {len(T)}) | rel-strength cuts (train) lo {lo:+.2f} hi {hi:+.2f} | DD60 deep cut {dd:+.2f}')
def st(x): return f'n{len(x):4d} reach20 {(x.PEAK>=.2).mean()*100:3.0f}%  reach50 {(x.PEAK>=.5).mean()*100:3.0f}%  exit med {x.r.median()*100:+4.0f}%  giveback med {x.gb.median()*100:3.0f}%' if len(x) >= 8 else f'n{len(x)} (too few)'
def d(df, c): a, b = df[df[c] == 1], df[df[c] == 0]; return np.array([(a.PEAK >= .2).mean() - (b.PEAK >= .2).mean(), a.r.median() - b.r.median()])
for c, lab in (('spyE', 'H1 SPY above 21 EMA'), ('iwmE', 'H2 IWM above 21 EMA'), ('relhi', 'H3 stock outrunning IWM (top third 20d rel)'), ('rello', 'H3b stock lagging IWM (bottom third)'), ('deep', 'H4 deep drop (DD60 worst third)')):
    print(f'\n{lab}')
    for e, m in (('2019-21 train', G.yr <= 2021), ('2022', G.yr == 2022), ('2023-25', G.yr.between(2023, 2025)), ('2026', G.yr == 2026)):
        print(f'   {e:14} yes {st(G[m & (G[c] == 1)])}\n   {"":14} no  {st(G[m & (G[c] == 0)])}')
    pt = d(T, c); bs = np.array([d(pd.concat([byM[m] for m in rng.choice(mos, len(mos))]), c) for _ in range(1000)])
    print(f'   TEST 2022+ yes-minus-no: reach20 {pt[0]*100:+.1f}pts CI [{np.percentile(bs[:,0],2.5)*100:+.1f},{np.percentile(bs[:,0],97.5)*100:+.1f}] | median exit {pt[1]*100:+.1f}pts CI [{np.percentile(bs[:,1],2.5)*100:+.1f},{np.percentile(bs[:,1],97.5)*100:+.1f}]')
print('\nCombined (test 2022+): SPY>EMA & IWM>EMA vs both below')
print('  both up  ', st(T[(T.spyE == 1) & (T.iwmE == 1)])); print('  both down', st(T[(T.spyE == 0) & (T.iwmE == 0)])); print('  split    ', st(T[T.spyE != T.iwmE]))
