"""966 (declared in IDEOLOGY before results): 1m vs 5m entries for the tree setups on the 6 names with 1m bars."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
N6 = ['AAPL', 'AMD', 'META', 'MSFT', 'NVDA', 'TSLA']
A = pd.read_pickle('/home/claude/data938/b966_1m.pkl'); B = pd.read_pickle('/home/claude/data938/b967.pkl'); B = B[B.tk.isin(N6) & (B.t >= '2023-11-01')].copy()
def setups(D):
    D['PB'] = (D.rg_W == 1) & (D.rg_D == -1) & (D.rg_4h == 1) & (D.rg_1h == 1); D['RULE'] = (D.dl_4h > .34) & (D.since_D > 3.38) & (D.since_D <= 4.48)
    D['per'] = np.where(D.t < '2025-01-01', 'P1 23-24', 'P2 25-26'); D['wk'] = D.t.dt.to_period('W'); D['tc'] = D.t + pd.to_timedelta(np.where(D.ltf == '1m', 1, 5), unit='m'); return D
A, B = setups(A), setups(B)
print(f"966 1m vs 5m ENTRIES, 6 names, {B.t.min():%Y-%m-%d} to {B.t.max():%Y-%m-%d}. 5m long flips {len(B):,}, 1m long flips {len(A):,}. Same higher-timeframe features and exits.")
def st(g, x):
    if len(g) == 0: return 'n 0'
    return f"n {len(g):5d} win {(g[f'ret_{x}'] > 0).mean():4.0%} med peak {g[f'peak_{x}'].median():+6.2%} ret {g[f'ret_{x}'].mean():+6.2%} worst5% {g[f'ret_{x}'].quantile(.05):+6.1%} hold {(g[f'hold_{x}'] / 78).median():4.1f}d"
verdict = True
for su in ('PB', 'RULE'):
    for x in ('X1', 'X2'):
        print(f"\n== {'PULLBACK' if su == 'PB' else '964c RULE'}, exit {x}")
        a, b = A[A[su]], B[B[su]]; fa = a.sort_values('t').groupby(['tk', 'wk']).head(1); fb = b.sort_values('t').groupby(['tk', 'wk']).head(1)
        for p in ('P1 23-24', 'P2 25-26', 'all'):
            sel = (lambda g: g) if p == 'all' else (lambda g, p=p: g[g.per == p])
            print(f"  {p:9s} every entry  5m {st(sel(b), x)}\n  {'':9s}              1m {st(sel(a), x)}")
            f5, f1 = sel(fb), sel(fa); print(f"  {'':9s} first/wk     5m {st(f5, x)}\n  {'':9s}              1m {st(f1, x)}")
            if p != 'all' and x == 'X1':
                ok = (f1.ret_X1 > 0).mean() > (f5.ret_X1 > 0).mean() and f1.peak_X1.median() > f5.peak_X1.median() and f1.ret_X1.mean() > f5.ret_X1.mean()
                verdict &= ok; print(f"  {'':9s} -> 1m first/wk better on win, peak AND return: {ok}")
        if x == 'X1':
            m = fa.merge(fb, on=['tk', 'wk'], suffixes=('_1', '_5'))
            early = (m.tc_5 - m.tc_1).dt.total_seconds() / 60; px = m.c_1 / m.c_5 - 1
            print(f"  stock-weeks where both fire: {len(m)} of {len(fb)} (5m) / {len(fa)} (1m). 1m first entry came first in {(early > 0).mean():.0%};"
                  f" median {early.median():.0f} min earlier (same day {(m.tc_1.dt.date == m.tc_5.dt.date).mean():.0%}); 1m entry price vs 5m: median {px.median():+.2%}, mean {px.mean():+.2%}, lower in {(px < 0).mean():.0%}")
            print(f"  stock-weeks with a 1m entry but no 5m entry: {len(fa) - len(m)} -> {st(fa[~fa.set_index(['tk', 'wk']).index.isin(m.set_index(['tk', 'wk']).index)], x)}")
print(f"\nVERDICT (1m first entry per stock-week beats 5m on win, peak and return, X1, both setups, both periods): {'PASS, 1m worth it' if verdict else 'FAIL, 5m is enough'}")
