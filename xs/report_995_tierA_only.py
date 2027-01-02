"""995: tier A frequency + tier A-only vs A+B books (86 names, 15m entries, 980 rules). python -I."""
import sys, json, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
T = pd.read_pickle('/home/claude/data938/t981.pkl'); T['yr'] = T.t.dt.year
print("995 TIER A FREQUENCY (86 names, 15m entries)")
for tier in ('A', 'B'):
    G = T[T.TIER == tier].sort_values('t'); last = {}; keep = []
    for i, r in G.iterrows():
        if r.tk in last and r.t <= last[r.tk]: continue
        keep.append(i); last[r.tk] = r.exit_new
    E = G.loc[keep]; yrs = (T.t.max() - T.t.min()).days / 365.25
    print(f"  tier {tier}: raw signals {len(G) / yrs:.0f}/yr, setups (one per stock until exit) {len(E) / yrs:.0f}/yr, names {G.tk.nunique()}")
    print("    setups by year: " + ' '.join(f"{y}:{n}" for y, n in E.groupby('yr').size().items()))
src8 = open('xs/report_980_books.py').read(); j0 = src8.index('def yd('); j1 = src8.index('PX = '); k0 = src8.index('days = PX'); k1 = src8.index('print(f"980 BOOKS')
COST = .0002
exec(src8[j0:j1]); PX = {tk: yd(tk) for tk in open('/home/claude/data980/names.txt').read().split()}
def book(df): return pd.DataFrame(dict(tk=df.tk, t_in=df.t, px_in=df.c, t_out=df.exit_new, px_out=df.c * (1 + df.r_new), prio=np.where(df.TIER == 'A', 0, 1), cost=COST))
print("\n  BOOKS (equity/N, one per stock, compounding, daily MTM): CAGR / max DD / Sharpe / trades a year / slots used")
for lab, (LO, HI) in (('2019-21', ('2019-01-02', '2021-12-31 23:59')), ('2022+', ('2022-01-01', '2026-09-14 23:59')), ('full', ('2019-01-02', '2026-09-14 23:59'))):
    LO, HI = pd.Timestamp(LO), pd.Timestamp(HI); line = []
    for nm, df, n_ in (('A only, 6 slots', T[T.TIER == 'A'], 6), ('A only, 4 slots', T[T.TIER == 'A'], 4), ('A+B, 6 slots', T, 6)):
        N = n_; exec(src8[k0:k1]); r = run(book(df))
        line.append(f"{nm}: {r['cagr']:+6.1%} / {r['dd']:+6.1%} / {r['sharpe']:4.2f} / {r['tpy']:3.0f} / {r['slots']:.1f}")
        if lab == 'full': yrs_ = r['yr']
    print(f"  {lab:8s} " + ' | '.join(line))
for nm, df, n_ in (('A only, 6 slots', T[T.TIER == 'A'], 6), ('A+B, 6 slots', T, 6)):
    LO, HI, N = pd.Timestamp('2019-01-02'), pd.Timestamp('2026-09-14 23:59'), n_; exec(src8[k0:k1]); r = run(book(df))
    print(f"  by year {nm:16s}: " + ' '.join(f"{d.year}:{v:+.0%}" for d, v in r['yr'].items()))
