"""971c (exploratory, declared before results): the pullback's edge by SPY's 4h / daily / weekly vector."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
a = SM.load(glob.glob(SM.LSE + 'SPY_15m_*.parquet')[0]); b = SM.load(glob.glob(SM.LSE + 'SPY_5m_*.parquet')[0])
L = pd.concat([a[a.index < b.index[0]], SM.agg(b, 15)]).sort_index(); L = L[~L.index.duplicated()]          # SPY 15m RTH, 2018-01 .. 2026-08
HT = M.htf_frames(L, ('4h', 'D', 'W')); SPY = {}
for tf in ('4h', 'D', 'W'):
    X = HT[tf]; rg, *_ = M.vec(X); SPY[tf] = (X.index.values, rg)
B = pd.read_pickle('/home/claude/data938/b967.pkl'); B['yr'] = B.t.dt.year; B['per'] = np.where(B.yr <= 2021, '2018-21', '2022+')
B['era'] = pd.cut(B.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
B['PB'] = (B.rg_W == 1) & (B.rg_D == -1) & (B.rg_4h == 1) & (B.rg_1h == 1); B['RULE'] = (B.dl_4h > .34) & (B.since_D > 3.38) & (B.since_D <= 4.48); B['ALIGN'] = B.ema100_4h > 0
for tf, (ix, rg) in SPY.items():
    p = np.searchsorted(ix, B.t.values, side='right') - 2; B[f'spy_{tf}'] = np.where((p >= 0) & (B.t <= L.index[-1]), rg[np.clip(p, 0, None)], np.nan)   # last COMPLETED bar
B = B[B[['spy_4h', 'spy_D', 'spy_W']].notna().all(axis=1)]
def m(g): return f"{(g.ret_X1 > 0).mean():4.0%} / {g.ret_X1.mean() * 100:+5.2f}% (n {len(g):5d})" if len(g) else 'n 0'
def mm(g): return ((g.ret_X1 > 0).mean(), g.ret_X1.mean() * 100, len(g))
print(f"971c PULLBACK and RULE by SPY's own vectors (last completed bar of each), {len(B):,} 5m long flips through {B.t.max():%Y-%m-%d}. Cells: win / return per trade.")
pairs = (('PULLBACK', B.PB, B.RULE & ~B.PB, 'rest of the rule'), ('964c RULE', B.RULE, B.ALIGN & ~B.RULE, 'rest of ALIGN'))
for nm, f, r, rn in pairs:
    print(f"\n== {nm} vs {rn}")
    for tf in ('4h', 'D', 'W'):
        for st, lab in ((1, 'bull'), (-1, 'bear')):
            g = B[B[f'spy_{tf}'] == st]; a, b_ = g[f[g.index]], g[r[g.index]]
            per = ' | '.join(f"{pp}: {m(a[a.per == pp])} vs {m(b_[b_.per == pp])}" for pp in ('2018-21', '2022+'))
            print(f"  SPY {tf:2s} {lab}: {m(a)} vs {m(b_)}   [{per}]")
    print("  all 3 SPY timeframes (4h D W):")
    for k, g in B.groupby(['spy_4h', 'spy_D', 'spy_W']):
        a, b_ = g[f[g.index]], g[r[g.index]]
        if len(a) >= 30: print(f"    {''.join('+' if x == 1 else '-' if x == -1 else '0' for x in k)}  {m(a)} vs {m(b_)}")
print("\n== PULLBACK by era, SPY daily bear vs bull (and the rest of the rule)")
for tf in ('4h', 'D', 'W'):
    rows = []
    for st in (-1, 1):
        g = B[B[f'spy_{tf}'] == st]; cells = []
        for e, h in g.groupby('era', observed=True):
            a, b_ = h[h.PB], h[h.RULE & ~h.PB]; cells.append(f"{e} {m(a)} vs {mm(b_)[1]:+.1f}%")
        rows.append(f"  SPY {tf} {'bear' if st < 0 else 'bull'}: " + ' ; '.join(cells))
    print('\n'.join(rows))
print("\n== leave-best-era-out, PULLBACK vs rest of the rule inside each SPY-bear regime")
for tf in ('4h', 'D', 'W'):
    g = B[B[f'spy_{tf}'] == -1]; d = []
    for e, h in g.groupby('era', observed=True):
        a, b_ = h[h.PB], h[h.RULE & ~h.PB]
        if len(a) >= 20: d.append((e, a.ret_X1.mean() - b_.ret_X1.mean()))
    best = max(d, key=lambda z: z[1])[0]; h = g[g.era != best]; a, b_ = h[h.PB], h[h.RULE & ~h.PB]
    print(f"  SPY {tf} bear, drop {best}: pullback {m(a)} vs rest {m(b_)} -> {'holds' if mm(a)[0] > mm(b_)[0] and mm(a)[1] > mm(b_)[1] else 'does not hold'}")
