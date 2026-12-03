"""Report 613 (Dec 3 2026, Rey: 'sometimes we chop out and go the opposite direction, that's the Wyckoff / AMD problem'). DECLARED BEFORE RESULTS.
Reading: a quick stop-out (the vector flips back within days at a loss) is the manipulation / spring leg; the real move comes AFTER the chop. Testable form: for long-only vector trades, the trade that follows a CHOP-OUT (previous trade lost and lasted <= 10 calendar days) is better than the trade that follows anything else, and the days after a chop-out exit drift up more than after other exits.
Books: small-cap daily flips (638 gated trades, report 608 population, per ticker, consecutive trades) and SPY / QQQ long-only vector trades (report 612 rules, small n so shown as a list only). Features at the previous exit only (no look-ahead): CHOP = prev gross < 0 and prev hold <= 10 days. Reads: next-trade net return after CHOP vs non-CHOP (cluster by month), share of next trades that are winners, by era 2018-21 | 2022-23 | 2024-26, and the forward 10-day return of the stock from the chop exit open vs other exits. Hypothesis direction: CHOP better. Bar: same sign in all eras and pooled t >= 2.
"""
import numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
T = pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/t608.pkl'); T = T[T.tf == 'D'].sort_values(['tk', 't']).copy()
T['gross'] = T.gross; T['prev_g'] = T.groupby('tk').gross.shift(1); T['prev_h'] = T.groupby('tk').hold.shift(1); T['prev_exit'] = T.groupby('tk').t.shift(1) + pd.to_timedelta(T.groupby('tk').hold.shift(1), unit='D')
T['chop'] = (T.prev_g < 0) & (T.prev_h <= 10); N = T[T.prev_g.notna()].copy(); N['m'] = N.t.dt.to_period('M'); N['net'] = N.gross - .01
def tt(g, col='net'): return sm.OLS(g[col].values, np.ones(len(g))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.m)[0]}).tvalues[0] if len(g) > 8 else np.nan
def line(g, lab): return f'  {lab:<10} n {len(g):4d} net {g.net.mean()*100:+7.2f}% med {g.net.median()*100:+6.2f}% win {(g.net>0).mean()*100:3.0f}% t {tt(g):+4.1f}'
print(f'small-cap daily flips with a prior trade: {len(N)}; chop share {N.chop.mean()*100:.0f}%')
print(line(N[N.chop], 'after CHOP')); print(line(N[~N.chop], 'other'))
f = sm.OLS(N.net, sm.add_constant(N.chop.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(N.m)[0]}); print(f'  diff {f.params.iloc[1]*100:+.2f}pp cluster t {f.tvalues.iloc[1]:+.2f}')
N['era'] = np.where(N.t.dt.year <= 2021, '2018-21', np.where(N.t.dt.year <= 2023, '2022-23', '2024-26'))
for e in ('2018-21', '2022-23', '2024-26'):
    g = N[N.era == e]; a, b = g[g.chop], g[~g.chop]; print(f'  {e}: CHOP n {len(a)} {a.net.mean()*100:+7.2f}% (win {(a.net>0).mean()*100:.0f}%) | other n {len(b)} {b.net.mean()*100:+7.2f}% (win {(b.net>0).mean()*100:.0f}%) | diff {(a.net.mean()-b.net.mean())*100:+.2f}pp')
# consecutive chop depth
N['k'] = N.groupby('tk').chop.transform(lambda s: s.astype(int).groupby((s != s.shift()).cumsum()).cumsum() * s)
print('  by number of consecutive chop-outs before the trade (k):'); [print(line(N[(N.k == k) if k < 3 else (N.k >= 3)], f'k={k if k<3 else ">=3"}')) for k in (0, 1, 2, 3)]
