"""993 (declared): tree universe by options-ratio cut (today's ratios; NOT point-in-time). Run with python -I."""
import sys, json, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None))
T = pd.read_pickle('/home/claude/data938/t981.pkl')
O = pd.read_csv('/home/claude/wt_main/live_data/optvol_ratio_live.csv', parse_dates=['date']); O = O[O.sh > 0]; O['r'] = O.opt_contracts * 100 / O.sh
RAT = O.pivot_table(index='date', columns='tk', values='r').sort_index().rolling(252, min_periods=60).median().ffill().iloc[-1]
T['ratio'] = T.tk.map(RAT)
T['bucket'] = pd.cut(T.ratio, [-1, .75, 1.0, 1.5, 2.5, 1e9], labels=['<0.75', '0.75-1', '1-1.5', '1.5-2.5', '>=2.5']).astype(str).replace('nan', 'no ratio')
def st(g): return f"win {(g.r_new > 0).mean():4.0%} peak {g.p_new.median():+6.2%} log {lr(g.r_new).mean():+6.2%} big {(g.r_new <= BIG).mean():5.1%} (n {len(g):5d}, {g.tk.nunique():2d} names)"
print("993 TREE BY OPTIONS RATIO (today's 252d median ratio; NOT point-in-time)")
for tier in ('A', 'B'):
    print(f"\n  tier {tier} per trade by ratio bucket:")
    for b in ['<0.75', '0.75-1', '1-1.5', '1.5-2.5', '>=2.5', 'no ratio']:
        g = T[(T.TIER == tier) & (T.bucket == b)]
        if len(g): print(f"    {b:9s} {st(g)}")
    for per in ('2018-21', '2022+'):
        g = T[(T.TIER == tier) & ((T.t.dt.year <= 2021) if per == '2018-21' else (T.t.dt.year >= 2022))]
        print(f"    {per}: " + ' | '.join(f"{b} {lr(x.r_new).mean():+.2%} (n {len(x)})" for b in ['<0.75', '0.75-1', '1-1.5', '1.5-2.5', '>=2.5', 'no ratio'] for x in [g[g.bucket == b]] if len(x)))
src8 = open('xs/report_980_books.py').read(); j0 = src8.index('def yd('); j1 = src8.index('PX = '); k0 = src8.index('days = PX'); k1 = src8.index('print(f"980 BOOKS')
LO, HI, COST, N = pd.Timestamp('2019-01-02'), pd.Timestamp('2026-09-14 23:59'), .0002, 6
exec(src8[j0:j1]); PX = {tk: yd(tk) for tk in open('/home/claude/data980/names.txt').read().split()}; exec(src8[k0:k1])
def book(df): return pd.DataFrame(dict(tk=df.tk, t_in=df.t, px_in=df.c, t_out=df.exit_new, px_out=df.c * (1 + df.r_new), prio=np.where(df.TIER == 'A', 0, 1), cost=COST))
UNI = {'>= 2.5': T.ratio >= 2.5, '>= 1.5 (live)': T.ratio >= 1.5, '>= 1.0': T.ratio >= 1.0, '>= 0.75': T.ratio >= .75, 'all with a ratio': T.ratio.notna(), 'all 86': T.ratio.notna() | T.ratio.isna()}
print(f"\n  BOOKS (6 slots, equity/6, one per stock, compounding, daily MTM, {LO:%Y-%m-%d} .. {HI:%Y-%m-%d}):")
print(f"  {'universe':24s} {'names':>5s} {'CAGR':>7s} {'maxDD':>7s} {'Sharpe':>6s} {'Calmar':>6s} {'trades/yr':>9s} {'win':>5s} {'payoff':>6s} {'slots':>5s}")
for tier in ('A', 'A+B'):
    for nm, m in UNI.items():
        G = T[m & ((T.TIER == 'A') if tier == 'A' else True)]; r = run(book(G))
        print(f"  tier {tier:3s} {nm:18s} {G.tk.nunique():5d} {r['cagr']:+7.1%} {r['dd']:+7.1%} {r['sharpe']:6.2f} {r['calmar']:6.2f} {r['tpy']:9.0f} {r['win']:5.0%} {r['payoff']:6.2f} {r['slots']:5.1f}")
print("\n  names by bucket: " + ' | '.join(f"{b}: {', '.join(sorted(T[T.bucket == b].tk.unique()))}" for b in ['<0.75', '0.75-1', '1-1.5', '1.5-2.5', '>=2.5', 'no ratio']))
