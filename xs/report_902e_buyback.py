# 902 T5: buyback open window vs blackout around earnings (lc). BBW flag.
import sys; sys.path.insert(0, '/home/claude/fartpie/xs')
import pandas as pd, numpy as np
from lib902 import bulls, overlay, tstat
E = pd.read_pickle('/home/claude/data902/earn.pkl'); P = pd.read_pickle('/home/claude/data902/daily.pkl')
spy = P['SPY'].Close; days = spy.index; sr = spy.pct_change()
BY = {}
for tk, v in E.items():
    rep = v.get('rep'); mc = v.get('mc')
    if rep is not None and len(rep.dropna()) and mc and mc > 0: BY[tk] = abs(rep.dropna().iloc[0]) / mc
BY = pd.Series(BY).sort_values(); top = set(BY[BY >= BY.median()].index)
print('buyback yield (latest annual repurchases / market cap), top half:', ', '.join(f'{k} {v * 100:.1f}%' for k, v in BY[BY >= BY.median()].sort_values(ascending=False).items()))
EV, rows = {}, []
for tk, v in E.items():
    ed = v.get('ed')
    if ed is None or not len(ed) or tk not in P: continue
    ex = P[tk].Close.reindex(days).pct_change() - sr
    evs = []
    for ts in ed.index:
        ts = pd.Timestamp(ts).tz_convert('America/New_York') if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts)
        d = ts.tz_localize(None).normalize(); i = days.searchsorted(d)
        if i >= len(days): continue
        if ts.hour >= 12 or days[i] != d: i = i + (1 if days[i] == d else 0)  # after the close -> reaction day is the next session
        if i + 25 >= len(days) or i < 21: continue
        evs.append(i)
        rows.append(dict(tk=tk, d=days[i], yr=days[i].year, top=tk in top, black=ex.iloc[i - 20: i - 1].mean() * 1e4, open=ex.iloc[i + 2: i + 26].mean() * 1e4))
    EV[tk] = sorted(set(evs))
X = pd.DataFrame(rows); X['diff'] = X.open - X.black
print(f'\nT5 raw: {len(X)} earnings events (2018+), mean daily stock-minus-SPY return (bp/day): blackout E-20..E-2 vs open window E+2..E+25')
print(X[X.yr >= 2018].groupby('top')[['black', 'open', 'diff']].agg(['mean', 'count']).round(2))
print('t of diff, top half:', round(tstat(X[(X.yr >= 2018) & X.top]['diff']), 2), ' bottom half:', round(tstat(X[(X.yr >= 2018) & ~X.top]['diff']), 2))
print('by year, top-half diff (bp/day):', X[(X.yr >= 2018) & X.top].groupby('yr')['diff'].mean().round(2).to_dict())
B = bulls(); B = B[B.book == 'lc'].copy(); B['BBW'] = False
for tk in top:
    for i in EV.get(tk, []):
        B.loc[(B.tk == tk) & (B.d >= days[i + 2]) & (B.d <= days[i + 25]), 'BBW'] = True
print('\nBBW (bull flip in the open window on a top-half buyback name):'); R = overlay(B, B.BBW, 'BBW')
print('\ncontext: within the top-half buyback names only (open window vs the rest of the quarter):')
T = B[B.tk.isin(top)]; overlay(T, T.BBW, 'BBW|top', by_era=False)
pd.to_pickle(dict(X=X, BY=BY, B=B[['t', 'tk', 'tf', 'net', 'BBW']]), '/home/claude/data902/r902e.pkl')
