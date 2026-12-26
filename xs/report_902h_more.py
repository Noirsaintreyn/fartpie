# 902 T9 (SQZ x IWM daily vector regime) + T10 (quarter-end window dressing, lc).
import sys; sys.path.insert(0, '/home/claude/fartpie/xs'); sys.path.insert(0, '/home/claude/wt_main/xs')
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from lib902 import bulls, overlay, tstat, A0
from vector_pine import run_state_machine
P = pd.read_pickle('/home/claude/data902/daily.pkl')
# ---- T9
I = P['IWM'].rename(columns=str.lower); reg = run_state_machine(I[['open', 'high', 'low', 'close']].assign(datetime=I.index))[0]
IR = pd.Series(reg, index=I.index).shift(1)     # state at the prior close
S = pd.read_pickle('/home/claude/data902/r902f.pkl')['B']; S['d'] = S.t.dt.normalize(); S['yr'] = S.t.dt.year; S['book'] = 'sc'
S['ibull'] = S.d.map(IR) == 1
print('T9: share of sc bull flips on IWM-bull days', round(S.ibull.mean(), 2), '| sc book bp/flip IWM-bull vs bear:', round(S[S.ibull].net.mean() * 1e4, 1), round(S[~S.ibull].net.mean() * 1e4, 1))
for nm, g in [('IWM bull', S[S.ibull]), ('IWM bear', S[~S.ibull])]:
    print(f'\nSQZ inside {nm} days:'); overlay(g, g.SQZ, f'SQZ|{nm}', by_era=True)
# ---- T10
LC = sorted(set(A0[A0.book == 'lc'].tk.unique()) - {'SPY'}); C = pd.DataFrame({x: P[x].Close for x in LC if x in P}); days = C.index
qe = sorted(set(days.to_series().groupby(days.to_period('Q')).max()))
rows, WIN = [], {}
for q in qe:
    i = days.get_loc(q)
    if i < 70 or i + 5 >= len(days): continue
    q0 = days[days.to_period('Q') == q.to_period('Q')][0]; j0 = days.get_loc(q0) - 1   # prior quarter's last close
    ref = i - 5
    qtd = C.iloc[ref] / C.iloc[j0] - 1; ok = qtd.notna() & C.iloc[i + 5].notna()
    w = qtd[ok] >= qtd[ok].quantile(.8)
    last5 = C.iloc[i] / C.iloc[ref] - 1; first5 = C.iloc[i + 5] / C.iloc[i] - 1
    WIN[q] = set(qtd[ok][w].index)
    rows.append(dict(q=q, yr=q.year, last_w=last5[ok][w].mean() * 100, last_r=last5[ok][~w].mean() * 100, first_w=first5[ok][w].mean() * 100, first_r=first5[ok][~w].mean() * 100))
X = pd.DataFrame(rows); X['last_d'] = X.last_w - X.last_r; X['first_d'] = X.first_w - X.first_r
print('\nT10 raw (lc, %): winners (top fifth QTD) minus rest, last 5 sessions of the quarter and first 5 of the next')
print('  last5 diff mean', round(X.last_d.mean(), 2), 't', round(tstat(X.last_d), 2), 'pos', f"{(X.last_d > 0).mean():.0%}", '| first5 diff mean', round(X.first_d.mean(), 2), 't', round(tstat(X.first_d), 2), 'pos', f"{(X.first_d > 0).mean():.0%}", '| quarters', len(X))
print('  by year last5/first5:', ' '.join(f"{y}:{g.last_d.mean():+.2f}/{g.first_d.mean():+.2f}" for y, g in X.groupby('yr')))
B = bulls(); B = B[B.book == 'lc'].copy(); B['QEW'] = False; B['QER'] = False
for q, ws in WIN.items():
    i = days.get_loc(q); a, b = days[i - 4], q; c, e = days[i + 1], days[i + 5]
    m = B.tk.isin(ws)
    B.loc[m & (B.d >= a) & (B.d <= b), 'QEW'] = True; B.loc[m & (B.d >= c) & (B.d <= e), 'QER'] = True
print('\nQEW (bull flip on a QTD winner in the last 5 sessions):'); overlay(B, B.QEW, 'QEW')
print('\nQER (bull flip on last quarter\'s winner in the first 5 sessions; avoid flag):'); overlay(B, B.QER, 'QER')
