"""982 (declared): point-in-time universe model for the tree (86 names, 15m entries, exit X1 + SPY daily). Run with python -I."""
import sys, json, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
from scipy.stats import spearmanr
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None)); NEW = 'ABNB APP AVGO BKNG CMG COIN CRWD CVNA C DLTR ENPH FDX GEV GS HOOD LMT LRCX LULU MU NFLX OXY PANW PENN PLTR PYPL QCOM SMCI UBER WYNN'.split()
T = pd.read_pickle('/home/claude/data938/t981.pkl'); SEC = json.load(open('/home/claude/wt_main/sp500_sectors.json'))
sp = SM.load(glob.glob(SM.LSE + 'SPY_15m_*.parquet')[0]); spd = sp.groupby(sp.index.normalize()).close.last(); spr = np.log(spd).diff()
TR = {}
for tk in sorted(T.tk.unique()):
    L = SM.load(glob.glob(f'{SM.LSE}{tk}_15m_*.parquet')[0]) if tk in NEW else SM.load(glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0])
    D = M.htf_frames(L, ('D',))['D']; rg, *_ = M.vec(D); fl = pd.Series(np.r_[0, (np.diff(rg) != 0).astype(int)], index=D.index)
    c = D.close; pc = c.shift(); tr = pd.concat([D.high - D.low, (D.high - pc).abs(), (D.low - pc).abs()], axis=1).max(axis=1)
    r = np.log(c).diff(); j = pd.concat([r, spr], axis=1).dropna(); cov = j.iloc[:, 0].rolling(252).cov(j.iloc[:, 1]); var = j.iloc[:, 1].rolling(252).var()
    TR[tk] = pd.DataFrame({'CHOP': fl.rolling(252).sum(), 'ER': (c - c.shift(252)).abs() / c.diff().abs().rolling(252).sum(), 'ATRP': tr.ewm(alpha=1 / 14, adjust=False).mean() / c,
                           'BETA': (cov / var).reindex(D.index), 'PX': c, 'first': D.index[0]}, index=D.index)
def prior(df, t):
    i = df.index.searchsorted(t.normalize()) - 1; return df.iloc[i] if i >= 0 else None
for c in ('CHOP', 'ER', 'ATRP', 'BETA'): T[c] = np.nan
for i, r in T.iterrows():
    p = prior(TR[r.tk], r.t)
    if p is not None: T.loc[i, ['CHOP', 'ER', 'ATRP', 'BETA']] = p[['CHOP', 'ER', 'ATRP', 'BETA']].values
print("982 A. PER-NAME tree results vs traits (86 names, 15m entries, new exit). Full-window traits, description only.")
rows = []
for tk, g in T.groupby('tk'):
    d = TR[tk]; rows.append(dict(tk=tk, set=g.set.iat[0], n=len(g), log=lr(g.r_new).mean(), win=(g.r_new > 0).mean(), big=(g.r_new <= BIG).mean(), chop=d.CHOP.mean(), er=d.ER.mean(), atrp=d.ATRP.mean(),
                                 beta=d.BETA.mean(), px=d.PX.median(), years=(d.index[-1] - d.index[0]).days / 365, sector=SEC.get(tk, '?')))
P = pd.DataFrame(rows).sort_values('log')
for c in ('chop', 'er', 'atrp', 'beta', 'px', 'years'):
    print(f"  Spearman(name's mean log return, {c:5s}) {spearmanr(P.log, P[c])[0]:+.2f} | (win rate, {c}) {spearmanr(P.win, P[c])[0]:+.2f} | (big-loss rate, {c}) {spearmanr(P.big, P[c])[0]:+.2f}")
print("  worst 12 names: " + ', '.join(f"{r.tk} {r.log:+.1%} (chop {r.chop:.0f}, ER {r.er:.2f}, beta {r.beta:.1f})" for r in P.head(12).itertuples()))
print("  best 12 names:  " + ', '.join(f"{r.tk} {r.log:+.1%} (chop {r.chop:.0f}, ER {r.er:.2f}, beta {r.beta:.1f})" for r in P.tail(12).iloc[::-1].itertuples()))
print("  by sector (mean of name log returns): " + ', '.join(f"{k} {v:+.1%} ({n})" for k, (v, n) in P.groupby('sector').agg(v=('log', 'mean'), n=('tk', 'size')).sort_values('v').iterrows()))
print("  worst-third names vs best-third (medians): " + ' | '.join(f"{c} {P.head(29)[c].median():.2f} vs {P.tail(29)[c].median():.2f}" for c in ('chop', 'er', 'atrp', 'beta', 'years')))
# B: point-in-time filters, books
src8 = open('xs/report_980_books.py').read(); j0 = src8.index('def yd('); j1 = src8.index('PX = '); k0 = src8.index('days = PX'); k1 = src8.index('print(f"980 BOOKS')
LO, HI, COST, N = pd.Timestamp('2019-01-02'), pd.Timestamp('2026-09-14 23:59'), .0002, 6
exec(src8[j0:j1]); PX = {tk: yd(tk) for tk in open('/home/claude/data980/names.txt').read().split()}; exec(src8[k0:k1])
def book(df): return pd.DataFrame(dict(tk=df.tk, t_in=df.t, px_in=df.c, t_out=df.exit_new, px_out=df.c * (1 + df.r_new), prio=np.where(df.TIER == 'A', 0, 1), cost=COST))
trn = T.yr.between(2019, 2021)
F = {'F1 skip choppiest third': T.CHOP > T.loc[trn, 'CHOP'].quantile(2 / 3), 'F2 skip lowest-ER third': T.ER < T.loc[trn, 'ER'].quantile(1 / 3),
     'F3 skip highest-beta third': T.BETA > T.loc[trn, 'BETA'].quantile(2 / 3), 'F4 skip highest-ATR% third': T.ATRP > T.loc[trn, 'ATRP'].quantile(2 / 3)}
print(f"\n982 B. POINT-IN-TIME FILTERS (cuts from 2019-21 trades: chop > {T.loc[trn, 'CHOP'].quantile(2 / 3):.0f} flips/yr, ER < {T.loc[trn, 'ER'].quantile(1 / 3):.3f}, beta > {T.loc[trn, 'BETA'].quantile(2 / 3):.2f}, ATR% > {T.loc[trn, 'ATRP'].quantile(2 / 3):.2%})")
print(f"  {'book':40s} {'CAGR':>7s} {'maxDD':>7s} {'Sharpe':>6s} {'Calmar':>6s} {'tr/yr':>5s} {'win':>5s} | kept trades log 2018-21 / 2022+ (all: {lr(T[T.per == '2018-21'].r_new).mean():+.2%} / {lr(T[T.per == '2022+'].r_new).mean():+.2%})")
base = {}
for tier in ('A', 'A+B'):
    G = T if tier == 'A+B' else T[T.TIER == 'A']; r = run(book(G)); base[tier] = r
    print(f"  tier {tier:3s} {'ALL 86 (no filter)':34s} {r['cagr']:+7.1%} {r['dd']:+7.1%} {r['sharpe']:6.2f} {r['calmar']:6.2f} {r['tpy']:5.0f} {r['win']:5.0%}")
for nm, m in F.items():
    ok = True; cells = []
    for tier in ('A', 'A+B'):
        G = T[~m] if tier == 'A+B' else T[~m & (T.TIER == 'A')]; r = run(book(G)); ok &= r['sharpe'] > base[tier]['sharpe'] and r['calmar'] > base[tier]['calmar']
        cells.append(f"  tier {tier:3s} {nm:34s} {r['cagr']:+7.1%} {r['dd']:+7.1%} {r['sharpe']:6.2f} {r['calmar']:6.2f} {r['tpy']:5.0f} {r['win']:5.0%}")
    k = T[~m]; kl = [lr(k[k.per == p].r_new).mean() for p in ('2018-21', '2022+')]; ok &= all(kl[i] > lr(T[T.per == p].r_new).mean() for i, p in enumerate(('2018-21', '2022+')))
    print('\n'.join(cells) + f" | kept {kl[0]:+.2%} / {kl[1]:+.2%} -> {'PASS' if ok else 'fail'}")
    print(f"      skipped trades: {m.mean():.0%}; skipped names most often: " + ', '.join(f"{a} {b:.0%}" for a, b in T[m].tk.value_counts(normalize=True).head(6).items()))
