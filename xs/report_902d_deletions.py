# 902 T4: S&P 500 deletions (fja05680/sp500 intervals). Raw vs SPY around the effective date; DELR flag on bull flips.
import sys; sys.path.insert(0, '/home/claude/fartpie/xs')
import pandas as pd, numpy as np
from lib902 import bulls, overlay, tstat
S = pd.read_pickle('/home/claude/data902/sp500_removed.pkl'); P = pd.read_pickle('/home/claude/data902/daily.pkl')
spy = P['SPY']; days = spy.index; rows = []
for _, r in S.iterrows():
    if r.tk not in P: continue
    z = P[r.tk].Close.reindex(days)
    ie = days.searchsorted(r.date)                      # first session out of the index (changes are effective before the open)
    if ie < 6 or ie + 20 >= len(days): continue
    w = z.iloc[ie - 6: ie + 21]
    if w.isna().any() or (w <= 0).any(): continue        # still trading 20 sessions later (drops mergers / delistings)
    def xr(a, b): return (z.iloc[b] / z.iloc[a] - 1) - (spy.Close.iloc[b] / spy.Close.iloc[a] - 1)
    rows.append(dict(tk=r.tk, co=r.co, date=r.date, yr=r.date.year, pre=xr(ie - 6, ie - 1), post5=xr(ie - 1, ie + 4), post20=xr(ie + 4, ie + 19)))
X = pd.DataFrame(rows)
print(f'T4 raw: {len(X)} S&P 500 deletions since mid-2017 still trading 20 sessions later (stock minus SPY, %):')
for c in ['pre', 'post5', 'post20']: print(f'  {c}: mean {X[c].mean() * 100:+.2f}  median {X[c].median() * 100:+.2f}  t {tstat(X[c]):.2f}  win {(X[c] > 0).mean():.2f}')
print('  by year (pre / post5 / post20 %):', ' '.join(f"{y}:{g.pre.mean() * 100:+.1f}/{g.post5.mean() * 100:+.1f}/{g.post20.mean() * 100:+.1f}({len(g)})" for y, g in X.groupby('yr')))
B = bulls(); B['DELR'] = False
for _, r in X.iterrows():
    ie = days.searchsorted(r.date); a = days[ie - 1]; b = days[min(ie + 19, len(days) - 1)]
    B.loc[(B.tk == r.tk) & (B.d >= a) & (B.d <= b), 'DELR'] = True
print('\ndeleted names in the flip books:', sorted(set(X.tk) & set(B.tk)), 'flagged flips', int(B.DELR.sum()))
if B.DELR.any(): R = overlay(B, B.DELR, 'DELR')
pd.to_pickle(dict(X=X), '/home/claude/data902/r902d.pkl')
