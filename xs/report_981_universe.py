"""981 (declared): the tree on 29 unseen names vs the original 57, 15m entries, exit X1 + SPY daily. Run with python -I."""
import sys, json, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None)); NEW = 'ABNB APP AVGO BKNG CMG COIN CRWD CVNA C DLTR ENPH FDX GEV GS HOOD LMT LRCX LULU MU NFLX OXY PANW PENN PLTR PYPL QCOM SMCI UBER WYNN'.split()
A = pd.read_pickle('/home/claude/data938/b981.pkl')
PB = (A.rg_W == 1) & (A.rg_D == -1) & (A.rg_4h == 1) & (A.rg_1h == 1); RU = (A.dl_4h > .34) & (A.since_D > 3.38) & (A.since_D <= 4.48)
T = A[PB | RU].copy().reset_index(drop=True); T['TIER'] = np.where(PB[PB | RU].values, 'A', 'B')
src = open('xs/report_975_market_exit.py').read(); i0 = src.index('def rth15'); i1 = src.index('VAR = {')
NS = {'np': np, 'pd': pd, 'glob': glob, 'M': M, 'SM': SM, 'json': json}; exec("SEC = {}; ETF = {}\n" + src[i0:i1].replace("for etf in set(ETF.values()):", "for etf in []:"), NS); BM, exit_for = NS['BM'], NS['exit_for']
T['r_new'], T['p_new'], T['exit_new'] = T.ret_X1.astype(float), T.peak_X1.astype(float), T.exit_X1
for tk, g in T.groupby('tk'):
    L = SM.load(glob.glob(f'{SM.LSE}{tk}_15m_*.parquet')[0]) if tk in NEW else SM.agg(SM.load(glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]), 15)
    ce = (L.index + pd.Timedelta('15min')).values; c, h, ix = L.close.values, L.high.values, L.index
    for i, r in g.iterrows():
        te = exit_for(BM[('SPY', 'D')], r.t, r.exit_X1)
        if te is None: continue
        j = ix.get_loc(r.t); k = np.searchsorted(ce, np.datetime64(te), side='right') - 1
        if k > j: T.at[i, 'r_new'] = c[k] / r.c - 1; T.at[i, 'p_new'] = h[j + 1:k + 1].max() / r.c - 1; T.at[i, 'exit_new'] = te
T['yr'] = T.t.dt.year; T['per'] = np.where(T.yr <= 2021, '2018-21', '2022+'); T['era'] = pd.cut(T.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
def st(g): return ((g.r_new > 0).mean(), g.p_new.median(), lr(g.r_new).mean(), (g.r_new <= BIG).mean(), len(g))
def fs(s): return f"win {s[0]:4.0%} peak {s[1]:+6.2%} log {s[2]:+6.2%} big {s[3]:5.1%} (n {s[4]:5d})"
print(f"981 TREE ON 29 UNSEEN NAMES vs the 57 (15m entries; exit X1 + SPY daily). Tree trades: old {(T.set == 'old').sum():,}, new {(T.set == 'new').sum():,}")
ok_trade = True
for tier in ('A', 'B', 'A+B'):
    G = T if tier == 'A+B' else T[T.TIER == tier]
    for p in ('2018-21', '2022+'):
        o, n = st(G[(G.set == 'old') & (G.per == p)]), st(G[(G.set == 'new') & (G.per == p)])
        if tier == 'A+B': ok_trade &= n[2] > 0 and n[0] >= o[0] - .03
        print(f"  tier {tier:3s} {p}: 57 names {fs(o)} | 29 NEW {fs(n)}")
    print(f"  tier {tier:3s} eras, NEW (win/log): " + ' ; '.join(f"{e} {st(g)[0]:.0%}/{st(g)[2]:+.1%} (n{len(g)})" for e, g in G[G.set == 'new'].groupby('era', observed=True)))
print("  new names, tree trades by stock (log / n): " + ', '.join(f"{k} {lr(g.r_new).mean():+.1%}/{len(g)}" for k, g in T[T.set == 'new'].groupby('tk')))
# books (980 rules)
src8 = open('xs/report_980_books.py').read(); j0 = src8.index('def yd('); j1 = src8.index('PX = '); k0 = src8.index('days = PX'); k1 = src8.index('print(f"980 BOOKS')
LO, HI, COST, N = pd.Timestamp('2019-01-02'), pd.Timestamp('2026-09-14 23:59'), .0002, 6
exec(src8[j0:j1]); PX = {tk: yd(tk) for tk in open('/home/claude/data980/names.txt').read().split()}; exec(src8[k0:k1])
def book(df): return pd.DataFrame(dict(tk=df.tk, t_in=df.t, px_in=df.c, t_out=df.exit_new, px_out=df.c * (1 + df.r_new), prio=np.where(df.TIER == 'A', 0, 1), cost=COST))
print(f"\n  BOOKS (6 slots, equity/6, one per stock, compounding, daily MTM, {LO:%Y-%m-%d} .. {HI:%Y-%m-%d}, 15m entries):")
print(f"  {'book':30s} {'CAGR':>7s} {'maxDD':>7s} {'Sharpe':>6s} {'Calmar':>6s} {'trades/yr':>9s} {'win':>5s} {'payoff':>6s} {'slots':>5s}")
R = {}
for tier in ('A', 'A+B'):
    G = T if tier == 'A+B' else T[T.TIER == 'A']
    for nm, s in (('57 only', G[G.set == 'old']), ('29 new only', G[G.set == 'new']), ('combined 86', G)):
        r = run(book(s)); R[(tier, nm)] = r
        print(f"  tier {tier:3s} {nm:21s} {r['cagr']:+7.1%} {r['dd']:+7.1%} {r['sharpe']:6.2f} {r['calmar']:6.2f} {r['tpy']:9.0f} {r['win']:5.0%} {r['payoff']:6.2f} {r['slots']:5.1f}")
ok_book = all(R[(t, 'combined 86')]['sharpe'] > R[(t, '57 only')]['sharpe'] and R[(t, 'combined 86')]['calmar'] > R[(t, '57 only')]['calmar'] for t in ('A', 'A+B'))
print(f"\n  VERDICT: new names' trades OK {ok_trade}; combined book beats 57-only on Sharpe AND Calmar for tier A and A+B: {ok_book} -> {'PASS (broaden)' if ok_trade and ok_book else 'FAIL (keep the 57, or see detail)'}")
yrs = list(range(2019, 2027))
for k, r in R.items(): print(f"    {k[0]:3s} {k[1]:12s} by year: " + ' '.join(f"{r['yr'].get(pd.Timestamp(f'{y}-12-31'), np.nan):+6.1%}" for y in yrs))
T.to_pickle('/home/claude/data938/t981.pkl')
