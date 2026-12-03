"""Report 611 (Dec 3 2026, Rey: 'could've caught the CL shorts with the vector', screenshot: CL1! daily 2020, vector bear through the $60 -> -$40 collapse). DECLARED BEFORE RESULTS.
One chart is one episode; the question is whether the vector's SHORT side on crude pays in general, or only in the 2020 collapse. Data: Yahoo CL=F daily front-month continuous 2000-2026 (UNADJUSTED: roll gaps from contango/backwardation are inside the returns, a noise source, flagged), results in $ per barrel per contract (points, like NQ; prices went negative in Apr 2020 so % is undefined).
Rules (the repo's): daily_small.run_state_machine; short = reg flips to bear at a daily close, entry next open, exit = first later close with the vector back to bull, exit next open; no stop, no time exit. Mirror long = bull flips, same exits. Cost 0.05 $/bbl round trip declared (about 2 ticks).
Hypothesis: crude trends persistently (momentum / hedging pressure / storage-driven regimes), so the vector's trend-following short pays in EVERY era, not just 2020. Mechanism for failure: crude's trends are choppy outside crisis windows and the unadjusted roll gaps (2020 contango especially) add noise.
Read: by era 2000-07 | 2008-17 | 2018 | 2019-21 (train) | 2022-23 | 2024-26, trade count, mean $/bbl net, median, win%, t (trade-clustered by flip month), and the SAME with the Feb-May 2020 trade(s) removed. Bar: positive mean in train and in 2018 / 2022-23 / 2024-26 with t >= 2 in the pooled test, and positive after removing 2020. Then the long side as a control.
"""
import sys, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT); import daily_small as DS
import yfinance as yf
d = yf.download('CL=F', start='2000-08-01', progress=False, auto_adjust=False); d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None); d = d[['open', 'high', 'low', 'close', 'volume']].dropna(); d['volume'] = d.volume.replace(0, 1)
print('CL bars', len(d), d.index.min().date(), d.index.max().date(), 'min close', d.close.min())
reg, lev, atr, _ = DS.run_state_machine(d.assign(datetime=d.index)); reg = np.asarray(reg); print('reg values', np.unique(reg[~np.isnan(reg)]), 'bear share', round((reg == -1).mean(), 2) if -1 in reg else '')
COST = .05; O = d.open.values; ix = d.index; n = len(d); rows = []
def eraof(y): return '2000-07' if y <= 2007 else '2008-17' if y <= 2017 else '2018' if y == 2018 else '2019-21' if y <= 2021 else '2022-23' if y <= 2023 else '2024-26'
for side, sg in (('SHORT', -1), ('LONG', 1)):
    i = 30
    while i < n - 2:
        if reg[i] == sg and reg[i - 1] != sg:
            j = i + 1
            while j < n - 1 and reg[j] == sg: j += 1
            if j < n - 1 and reg[j] != sg:
                pts = (O[j + 1] - O[i + 1]) * (-sg) * -1 if False else (O[j + 1] - O[i + 1]) * sg
                rows.append(dict(side=side, t=ix[i], x=ix[j + 1], pts=pts - COST, hold=(ix[j + 1] - ix[i + 1]).days))
            i = j
        else: i += 1
T = pd.DataFrame(rows); T['era'] = T.t.dt.year.map(eraof); T['m'] = T.t.dt.to_period('M'); T['c20'] = (T.t <= '2020-05-31') & (T.x >= '2020-02-15')
def ct(g): return sm.OLS(g.pts.values, np.ones(len(g))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.m)[0]}).tvalues[0] if len(g) > 8 else np.nan
def line(g, lab): return f'  {lab:<9} n {len(g):4d}  mean {g.pts.mean():+6.2f}  med {g.pts.median():+6.2f}  win {(g.pts>0).mean()*100:3.0f}%  t {ct(g):+4.1f}  hold {g.hold.mean():4.0f}d  sum {g.pts.sum():+7.1f}' if len(g) else f'  {lab:<9} n 0'
for side in ('SHORT', 'LONG'):
    S = T[T.side == side]; print(f'\n===== {side}: {len(S)} trades'); print(line(S, 'ALL')); [print(line(S[S.era == e], e)) for e in ('2000-07', '2008-17', '2018', '2019-21', '2022-23', '2024-26')]
    X = S[~S.c20]; print('  -- without the Feb-May 2020 episode:'); print(line(X, 'ALL ex20')); [print(line(X[X.era == e], e)) for e in ('2019-21',)]
    te = S[S.era.isin(['2018', '2022-23', '2024-26'])]; print(line(te, 'TEST'))
print('\nFeb-May 2020 short trades:'); print(T[(T.side == 'SHORT') & T.c20][['t', 'x', 'pts', 'hold']].round(2).to_string(index=False))
print('\nlargest 5 short trades:'); print(T[T.side == 'SHORT'].nlargest(5, 'pts')[['t', 'x', 'pts', 'hold']].round(2).to_string(index=False))
