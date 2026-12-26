# 902 T2: tax-loss selling / January rebound. Prior-year bottom-fifth YTD (to Dec 15) within each book.
import sys; sys.path.insert(0, '/home/claude/fartpie/xs')
import pandas as pd, numpy as np
from lib902 import bulls, overlay, tstat, A0
P = pd.read_pickle('/home/claude/data902/daily.pkl')
SC = sorted(A0[A0.book == 'sc'].tk.unique()); LC = sorted(set(A0[A0.book == 'lc'].tk.unique()) - {'SPY'})
spy = P['SPY'].Close
rows, LOS = [], {}
for book, U in [('lc', LC), ('sc', SC)]:
    C = pd.DataFrame({x: P[x].Close for x in U if x in P})
    for y in range(2017, 2026):
        try:
            c0 = C.loc[:f'{y - 1}-12-31'].iloc[-1]; c15 = C.loc[:f'{y}-12-15'].iloc[-1]; c31 = C.loc[:f'{y}-12-31'].iloc[-1]
        except IndexError: continue
        jan = C.loc[f'{y + 1}-01-01':].iloc[:10]
        if len(jan) < 10: continue
        ok = c0.notna() & c15.notna() & c31.notna() & jan.iloc[-1].notna() & (C.loc[f'{y}-01-01':f'{y}-12-15'].count() > 150)
        ytd = (c15 / c0 - 1)[ok]; los = ytd <= ytd.quantile(.2)
        dec = (c31 / c15 - 1)[ok]; jn = (jan.iloc[-1] / c31 - 1)[ok]
        LOS[(book, y + 1)] = set(ytd[los].index)
        rows.append(dict(book=book, yr=y, n=int(ok.sum()), dec_los=dec[los].mean() * 100, dec_rest=dec[~los].mean() * 100, jan_los=jn[los].mean() * 100, jan_rest=jn[~los].mean() * 100))
X = pd.DataFrame(rows); X['dec_diff'] = X.dec_los - X.dec_rest; X['jan_diff'] = X.jan_los - X.jan_rest
print('T2 raw (%, equal weight): Dec 15->Dec 31 and first 10 Jan sessions, prior-year YTD losers (bottom fifth) vs rest')
print(X.round(2).to_string(index=False))
print('note: sc names are today\'s names, so pre-2024 sc years are survivorship-biased (losers that died are missing)')
B = bulls(); B['jan10'] = False
for y in range(2018, 2027):
    j = spy.loc[f'{y}-01-01':].index[:10]
    if len(j): B.loc[B.d.isin(j), 'jan10'] = True
B['JANL'] = [bool(j) and (tk in LOS.get((bk, yr), set())) for j, tk, bk, yr in zip(B.jan10, B.tk, B.book, B.yr)]
print('\nJANL (bull flip in the first 10 Jan sessions on a prior-year loser):'); R = overlay(B, B.JANL, 'JANL')
print('\ncontext: inside January only (JANL vs other Jan flips):'); J = B[B.jan10]; overlay(J, J.JANL, 'JANL|jan', by_era=False)
B['DECL'] = [(t.month == 12 and t.day > 15) and (tk in LOS.get((bk, yr + 1), set())) for t, tk, bk, yr in zip(B.t, B.tk, B.book, B.yr)]
print('\ncontext (not declared): bull flips Dec 16-31 on current-year losers (still being sold):'); overlay(B, B.DECL, 'DECL', by_era=False)
pd.to_pickle(dict(X=X, LOS=LOS, B=B[['t', 'tk', 'tf', 'book', 'net', 'JANL', 'DECL']]), '/home/claude/data902/r902b.pkl')
